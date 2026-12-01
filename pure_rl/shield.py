"""Safety shield: 6D delta action -> safe 6-joint command (design spec §3.2, steps 1-6).

Pure numpy. The only state is the joint command vector `q_cmd`, owned by the caller.
The task-space command (tcp, pitch, q4, grip) is always re-derived from `q_cmd` by
closed-form FK, so the step-6 "re-sync" of the integrator holds by construction.
The same object runs in simulation and in the real-robot controller (it needs only
joint encoders `q_meas` and an optional monitor-clearance callable).

Deviations from the spec text (deliberate, documented):
  * Step 2 lead radius is `max(lead_m, ||tcp_cmd - tcp_meas||)` instead of a fixed
    0.030 m, so a = 0 never moves the command even when the tracking error > 30 mm.
  * Step 1 boxes are widened to include the current command value on each axis
    (`lo = min(lo, cur)`, `hi = max(hi, cur)`). Joint-space velocity scaling (step 4)
    and monitor scaling (step 5) interpolate in joint space, so FK(q_cmd) can end up a
    hair outside the xyz box; widening keeps the a = 0 invariant exact while still never
    letting the command move further outside the box.
  * When the requested pose equals the current command pose exactly, step 3 reuses
    q_cmd[:5] (it is by definition an exact IK solution) instead of re-solving, so the
    a = 0 invariant is exact and does not depend on min_wrist_z.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .kinematics import SURFACE_Z, SO101Kinematics

_TWO_PI = 2.0 * np.pi


def _wrap(x):
    return (x + np.pi) % _TWO_PI - np.pi


@dataclass
class ShieldResult:
    q_next: np.ndarray      # (6,) new command in the measured joint frame (no zero bias)
    ik_projected: bool      # step 3 changed pitch / shrank translation / held
    monitor_clamped: bool   # step 5 scaled the motion down
    vel_scale: float        # step 4 s_vel in (0, 1]
    lead_clipped: bool      # step 2 projected the target

    @property
    def shield_hard(self) -> bool:
        return bool(self.ik_projected or self.monitor_clamped)


class SafetyShield:
    def __init__(
        self,
        kin: SO101Kinematics,
        cfg_shield: dict,
        action_scale,
        dt: float = 0.10,
        clearance_fn: Optional[Callable[[np.ndarray], float]] = None,
    ) -> None:
        self.kin = kin
        self.dt = float(dt)
        self.clearance_fn = clearance_fn
        self.scale = np.asarray(action_scale, dtype=np.float64).reshape(6)

        c = cfg_shield
        self.box_lo = np.array(
            [
                c["x"][0], c["y"][0], SURFACE_Z + c["z_offset"][0],
                np.radians(c["pitch_deg"][0]), c["q4"][0], c["grip"][0],
            ],
            dtype=np.float64,
        )
        self.box_hi = np.array(
            [
                c["x"][1], c["y"][1], SURFACE_Z + c["z_offset"][1],
                np.radians(c["pitch_deg"][1]), c["q4"][1], c["grip"][1],
            ],
            dtype=np.float64,
        )
        self.lead_m = float(c["lead_m"])
        self.min_wrist_z = float(c["min_wrist_z"])
        self.alphas = tuple(float(a) for a in c["translation_alphas"])
        self.max_vel = np.asarray(c["max_vel"], dtype=np.float64).reshape(6)
        self.dq_max = self.max_vel * self.dt
        self.monitor_min_mm = float(c["monitor_min_mm"])
        self.monitor_scales = tuple(float(m) for m in c["monitor_scales"])

        # Pitch search offsets: -s, +s, -2s, +2s, ... covering the whole pitch box.
        step = np.radians(float(c["pitch_search_step_deg"]))
        span = float(self.box_hi[3] - self.box_lo[3])
        n = int(np.ceil(span / step)) + 1
        offs = []
        for k in range(1, n + 1):
            offs.extend((-k * step, +k * step))
        self._offsets = np.asarray(offs, dtype=np.float64)              # without 0
        self._offsets0 = np.concatenate([[0.0], self._offsets])          # with 0 first

        self._lo5 = kin.ranges[:5, 0]
        self._hi5 = kin.ranges[:5, 1]

    # ------------------------------------------------------------------ helpers
    def decompose(self, q_cmd) -> tuple[np.ndarray, float, float, float]:
        q = np.asarray(q_cmd, dtype=np.float64)
        return self.kin.fk_tcp(q), self.kin.pitch_of(q), float(q[4]), float(q[5])

    def _feasible_mask(self, tcp, q4: float, pitches: np.ndarray) -> np.ndarray:
        """Vectorized screen of kin.solve_all over many pitches (same math, no ranges on q0/q4)."""
        k = self.kin
        out = np.zeros(pitches.shape, dtype=bool)
        dx_w, dy_w, dz_w = k.tcp_offset_in_wrist(q4)
        y_tcp_arm = k.y_arm_wr + dy_w
        dx = float(tcp[0] - k.p_pan[0])
        dy = float(tcp[1] - k.p_pan[1])
        r_xy = float(np.hypot(dx, dy))
        if r_xy < abs(y_tcp_arm) + 1e-6:
            return out
        r_tcp = float(np.sqrt(r_xy * r_xy - y_tcp_arm * y_tcp_arm))
        q0 = float(-np.arctan2(dy, dx) + np.arctan2(y_tcp_arm, r_tcp))
        if not (self._lo5[0] - 1e-9 <= q0 <= self._hi5[0] + 1e-9):
            return out
        if not (self._lo5[4] - 1e-9 <= q4 <= self._hi5[4] + 1e-9):
            return out

        cp, sp = np.cos(pitches), np.sin(pitches)
        r_w = r_tcp - (dx_w * cp + dz_w * sp)
        z_w = float(tcp[2]) - (-dx_w * sp + dz_w * cp)
        dr = r_w - k.r_sh
        dz = z_w - k.z_sh
        cos_b = (dr * dr + dz * dz - k.L1 * k.L1 - k.L2 * k.L2) / (2.0 * k.L1 * k.L2)
        ok = (z_w >= self.min_wrist_z) & (cos_b >= -1.0) & (cos_b <= 1.0)
        if not ok.any():
            return out
        acos_b = np.arccos(np.clip(cos_b, -1.0, 1.0))
        phi_target = np.arctan2(-dz, dr)
        lo, hi = self._lo5 - 1e-9, self._hi5 + 1e-9
        branch_ok = np.zeros(pitches.shape, dtype=bool)
        for sgn in (1.0, -1.0):
            d_alpha = sgn * acos_b
            q2 = _wrap(d_alpha - (k.a2_0 - k.a1_0))
            k1 = k.L1 + k.L2 * np.cos(d_alpha)
            k2 = k.L2 * np.sin(d_alpha)
            q1 = _wrap(phi_target - np.arctan2(k2, k1) - k.a1_0)
            q3 = _wrap(pitches - q1 - q2)
            branch_ok |= (
                (q1 >= lo[1]) & (q1 <= hi[1])
                & (q2 >= lo[2]) & (q2 <= hi[2])
                & (q3 >= lo[3]) & (q3 <= hi[3])
            )
        return ok & branch_ok

    def _pitch_search(self, tcp, pitch: float, q4: float, q_ref, p_lo: float, p_hi: float,
                      include_zero: bool) -> Optional[np.ndarray]:
        offs = self._offsets0 if include_zero else self._offsets
        pitches = pitch + offs
        pitches = pitches[(pitches >= p_lo - 1e-12) & (pitches <= p_hi + 1e-12)]
        if pitches.size == 0:
            return None
        mask = self._feasible_mask(tcp, q4, pitches)
        for p in pitches[mask]:
            q = self.kin.solve_nearest(tcp, float(p), q4, q_ref=q_ref, min_wrist_z=self.min_wrist_z)
            if q is not None:
                return q
        return None

    # --------------------------------------------------------------------- step
    def step(self, a, q_cmd, q_meas) -> ShieldResult:
        kin = self.kin
        q_cmd = np.asarray(q_cmd, dtype=np.float64).reshape(6)
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(6)
        a = np.array(a, dtype=np.float64).reshape(6)
        a[~np.isfinite(a)] = 0.0
        np.clip(a, -1.0, 1.0, out=a)

        # 1. targets + box clamp (box widened to contain the current command value)
        tcp_cmd, pitch_cmd, q4_cmd, grip_cmd = self.decompose(q_cmd)
        cur = np.array([tcp_cmd[0], tcp_cmd[1], tcp_cmd[2], pitch_cmd, q4_cmd, grip_cmd])
        lo = np.minimum(self.box_lo, cur)
        hi = np.maximum(self.box_hi, cur)
        nxt = np.clip(cur + a * self.scale, lo, hi)
        tcp_next = nxt[:3].copy()
        pitch_next, q4_next, grip_next = float(nxt[3]), float(nxt[4]), float(nxt[5])

        # 2. lead limit around FK(q_meas)
        tcp_meas = kin.fk_tcp(q_meas)
        radius = max(self.lead_m, float(np.linalg.norm(tcp_cmd - tcp_meas)))
        d = tcp_next - tcp_meas
        dist = float(np.linalg.norm(d))
        lead_clipped = False
        if dist > radius:
            tcp_next = tcp_meas + d * (radius / dist)
            lead_clipped = True

        # 3. IK with pitch-priority projection (never None)
        ik_projected = False
        if (
            np.array_equal(tcp_next, tcp_cmd)
            and pitch_next == pitch_cmd
            and q4_next == q4_cmd
        ):
            q_ik = q_cmd[:5].copy()
        else:
            q_ik = kin.solve_nearest(
                tcp_next, pitch_next, q4_next, q_ref=q_cmd, min_wrist_z=self.min_wrist_z
            )
            if q_ik is None:
                ik_projected = True
                p_lo, p_hi = float(lo[3]), float(hi[3])
                q_ik = self._pitch_search(tcp_next, pitch_next, q4_next, q_cmd, p_lo, p_hi, False)
                if q_ik is None:
                    dtcp = tcp_next - tcp_cmd
                    for alpha in self.alphas:
                        tcp_try = tcp_cmd + alpha * dtcp
                        q_ik = self._pitch_search(tcp_try, pitch_next, q4_next, q_cmd, p_lo, p_hi, True)
                        if q_ik is not None:
                            break
                if q_ik is None:
                    q_ik = q_cmd[:5].copy()
        q_cand = np.empty(6, dtype=np.float64)
        q_cand[:5] = q_ik
        q_cand[5] = grip_next

        # 4. direction-preserving joint velocity limit
        dq = q_cand - q_cmd
        s_vel = float(min(1.0, np.min(self.dq_max / np.maximum(np.abs(dq), 1e-12))))
        q_vel = q_cmd + s_vel * dq if s_vel < 1.0 else q_cand

        # 5. monitor clearance
        monitor_clamped = False
        q_next = q_vel
        if self.clearance_fn is not None and float(self.clearance_fn(q_vel)) < self.monitor_min_mm:
            monitor_clamped = True
            q_next = q_cmd.copy()
            for m in self.monitor_scales:
                q_try = q_cmd + m * (q_vel - q_cmd)
                if m <= 0.0 or float(self.clearance_fn(q_try)) >= self.monitor_min_mm:
                    q_next = q_try
                    break

        # 6. caller sets q_cmd <- q_next; task-space command is re-derived by FK.
        q_next = np.clip(q_next, kin.ranges[:, 0], kin.ranges[:, 1])
        return ShieldResult(
            q_next=q_next,
            ik_projected=ik_projected,
            monitor_clamped=monitor_clamped,
            vel_scale=s_vel,
            lead_clipped=lead_clipped,
        )
