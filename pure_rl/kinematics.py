"""SO-101 task constants, closed-form 6-DOF IK and closed-form FK.

MuJoCo is used only in `SO101Kinematics.from_model()` to read the link geometry.
After construction every method is pure numpy, so the same object can run inside a
real-robot controller that only has joint encoders.

IK geometry copied from phase1/kinematics_6d.py (SO101AnalyticalIK) and cleaned up:
  * solve_all()      -> both elbow branches
  * solve_nearest()  -> branch closest to a reference configuration (no branch jumps)
  * fk_tcp()         -> new closed-form forward kinematics of the `gripperframe` site
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# --- Task constants (base_link frame, meters) -------------------------------------
SURFACE_Z = -0.0048495945
CUBE_HALF = 0.0125
CUBE_CENTER_Z = SURFACE_Z + CUBE_HALF + 0.0005
TARGET_XY = np.array([0.390, 0.000], dtype=np.float64)
TARGET_HALF = 0.025  # 50 x 50 mm target square
SPAWN_X = (0.270, 0.330)
SPAWN_Y = (-0.060, 0.060)

# Observation normalization box (same as the design spec)
WS_LO = np.array([0.15, -0.15, SURFACE_Z], dtype=np.float64)
WS_HI = np.array([0.45, 0.15, SURFACE_Z + 0.22], dtype=np.float64)

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


def wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def yaw_mod_90(yaw_rad: float) -> float:
    """Fold a cube yaw into [-45, +45] deg using its 4-fold symmetry."""
    return float(((yaw_rad + 0.25 * np.pi) % (0.5 * np.pi)) - 0.25 * np.pi)


def lin_norm(x, lo, hi):
    """Map [lo, hi] -> [-1, 1] with clipping."""
    x = np.asarray(x, dtype=np.float64)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    return np.clip(2.0 * (x - lo) / np.maximum(hi - lo, 1e-9) - 1.0, -1.0, 1.0)


@dataclass
class SO101Kinematics:
    """Closed-form kinematics of the SO-101 arm (5 arm joints + gripper)."""

    ranges: np.ndarray          # (6, 2) joint limits [rad]
    p_pan: np.ndarray           # shoulder_pan anchor (world)
    r_sh: float
    z_sh: float
    y_arm_wr: float
    L1: float
    L2: float
    a1_0: float
    a2_0: float
    w_to_r: np.ndarray
    r_to_tcp0: np.ndarray
    delta0: float

    # ------------------------------------------------------------------ build
    @classmethod
    def from_model(cls, model) -> "SO101Kinematics":
        import mujoco

        d = mujoco.MjData(model)
        mujoco.mj_resetData(model, d)
        mujoco.mj_forward(model, d)

        jid = {n: int(model.joint(n).id) for n in JOINT_NAMES}
        sid_tcp = int(model.site("gripperframe").id)
        ranges = np.array([model.jnt_range[jid[n]] for n in JOINT_NAMES], dtype=np.float64)

        p_pan = d.xanchor[jid["shoulder_pan"]].copy()
        p_sh = d.xanchor[jid["shoulder_lift"]].copy()
        p_el = d.xanchor[jid["elbow_flex"]].copy()
        p_wr_f = d.xanchor[jid["wrist_flex"]].copy()
        p_wr_r = d.xanchor[jid["wrist_roll"]].copy()
        p_tcp0 = d.site_xpos[sid_tcp].copy()

        v1 = np.array([p_el[0] - p_sh[0], p_el[2] - p_sh[2]], dtype=np.float64)
        v2 = np.array([p_wr_f[0] - p_el[0], p_wr_f[2] - p_el[2]], dtype=np.float64)

        a0 = -d.xaxis[jid["wrist_roll"]]
        h0 = d.xaxis[jid["gripper"]]
        c0 = np.cross(h0, a0)
        c0 /= np.linalg.norm(c0)

        return cls(
            ranges=ranges,
            p_pan=p_pan,
            r_sh=float(p_sh[0] - p_pan[0]),
            z_sh=float(p_sh[2]),
            y_arm_wr=float(p_wr_f[1] - p_pan[1]),
            L1=float(np.hypot(v1[0], v1[1])),
            L2=float(np.hypot(v2[0], v2[1])),
            a1_0=float(np.arctan2(-v1[1], v1[0])),
            a2_0=float(np.arctan2(-v2[1], v2[0])),
            w_to_r=(p_wr_r - p_wr_f).copy(),
            r_to_tcp0=(p_tcp0 - p_wr_r).copy(),
            delta0=float(np.arctan2(-c0[1], c0[2])),
        )

    # ------------------------------------------------------------- geometry
    def tcp_offset_in_wrist(self, q4: float) -> tuple[float, float, float]:
        c4, s4 = float(np.cos(q4)), float(np.sin(q4))
        dx = float(self.w_to_r[0] + self.r_to_tcp0[0])
        dy = float(self.w_to_r[1] + self.r_to_tcp0[1] * c4 + self.r_to_tcp0[2] * s4)
        dz = float(self.w_to_r[2] - self.r_to_tcp0[1] * s4 + self.r_to_tcp0[2] * c4)
        return dx, dy, dz

    @staticmethod
    def pitch_of(q) -> float:
        """Gripper approach pitch (rad, positive = pointing down) = q1 + q2 + q3."""
        return float(q[1] + q[2] + q[3])

    def closing_axis_world(self, q0: float, pitch_rad: float, q4: float) -> np.ndarray:
        ang = q4 - self.delta0
        c_r = float(np.sin(pitch_rad) * np.cos(ang))
        c_y = float(np.sin(ang))
        c_z = float(np.cos(pitch_rad) * np.cos(ang))
        cq0, sq0 = float(np.cos(q0)), float(np.sin(q0))
        return np.array([c_r * cq0 + c_y * sq0, -c_r * sq0 + c_y * cq0, c_z], dtype=np.float64)

    def approach_axis_world(self, q0: float, pitch_rad: float) -> np.ndarray:
        cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
        cq0, sq0 = float(np.cos(q0)), float(np.sin(q0))
        return np.array([cp * cq0, -cp * sq0, -sp], dtype=np.float64)

    def ee_yaw(self, q) -> float:
        """World yaw of the jaw closing axis (used for cube-face alignment)."""
        c = self.closing_axis_world(float(q[0]), self.pitch_of(q), float(q[4]))
        return float(np.arctan2(c[1], c[0]))

    def roll_for_closing_yaw(self, q0: float, pitch_rad: float, desired_world_yaw: float) -> float:
        phi_arm = wrap_pi(desired_world_yaw + q0)
        sp = max(float(np.sin(pitch_rad)), 1e-4)
        ang = float(np.arctan2(sp * np.sin(phi_arm), np.cos(phi_arm)))
        q4_raw = self.delta0 + ang
        lo, hi = float(self.ranges[4, 0]), float(self.ranges[4, 1])
        candidates = [q4_raw, q4_raw - 2.0 * np.pi, q4_raw + 2.0 * np.pi]
        in_range = [c for c in candidates if lo <= c <= hi]
        if in_range:
            return float(min(in_range, key=abs))
        best = min(candidates, key=lambda c: min(abs(c - lo), abs(c - hi)))
        return float(np.clip(best, lo, hi))

    # ------------------------------------------------------------------- FK
    def fk_tcp(self, q) -> np.ndarray:
        """World position of the `gripperframe` site for joint angles q[:5]."""
        q0, q1, q2, q3, q4 = (float(v) for v in q[:5])
        al1 = q1 + self.a1_0
        al2 = q1 + q2 + self.a2_0
        r_w = self.r_sh + self.L1 * np.cos(al1) + self.L2 * np.cos(al2)
        z_w = self.z_sh - self.L1 * np.sin(al1) - self.L2 * np.sin(al2)
        p = q1 + q2 + q3
        dx, dy, dz = self.tcp_offset_in_wrist(q4)
        cp, sp = np.cos(p), np.sin(p)
        r_t = r_w + dx * cp + dz * sp
        z_t = z_w - dx * sp + dz * cp
        y_arm = self.y_arm_wr + dy
        theta = np.arctan2(y_arm, r_t) - q0
        radius = np.hypot(r_t, y_arm)
        return np.array(
            [self.p_pan[0] + radius * np.cos(theta), self.p_pan[1] + radius * np.sin(theta), z_t],
            dtype=np.float64,
        )

    # ------------------------------------------------------------------- IK
    def solve_all(
        self, target_xyz, pitch_rad: float, q4: float, min_wrist_z: float = 0.022
    ) -> list[np.ndarray]:
        """All in-range 5-joint solutions (elbow branch +1 first, then -1)."""
        dx_w, dy_w, dz_w = self.tcp_offset_in_wrist(q4)
        y_tcp_arm = self.y_arm_wr + dy_w
        dx = float(target_xyz[0] - self.p_pan[0])
        dy = float(target_xyz[1] - self.p_pan[1])
        r_xy = float(np.hypot(dx, dy))
        if r_xy < abs(y_tcp_arm) + 1e-6:
            return []
        r_tcp = float(np.sqrt(r_xy * r_xy - y_tcp_arm * y_tcp_arm))
        q0 = float(-np.arctan2(dy, dx) + np.arctan2(y_tcp_arm, r_tcp))

        cp, sp = float(np.cos(pitch_rad)), float(np.sin(pitch_rad))
        r_w = r_tcp - (dx_w * cp + dz_w * sp)
        z_w = float(target_xyz[2]) - (-dx_w * sp + dz_w * cp)
        if z_w < min_wrist_z:
            return []

        dr = r_w - self.r_sh
        dz = z_w - self.z_sh
        cos_b = (dr * dr + dz * dz - self.L1 * self.L1 - self.L2 * self.L2) / (2.0 * self.L1 * self.L2)
        if cos_b < -1.0 or cos_b > 1.0:
            return []

        lo5, hi5 = self.ranges[:5, 0], self.ranges[:5, 1]
        out: list[np.ndarray] = []
        for sgn in (+1.0, -1.0):
            d_alpha = sgn * float(np.arccos(np.clip(cos_b, -1.0, 1.0)))
            q2 = wrap_pi(d_alpha - (self.a2_0 - self.a1_0))
            phi_target = float(np.arctan2(-dz, dr))
            k1 = self.L1 + self.L2 * float(np.cos(d_alpha))
            k2 = self.L2 * float(np.sin(d_alpha))
            q1 = wrap_pi(phi_target - float(np.arctan2(k2, k1)) - self.a1_0)
            q3 = wrap_pi(pitch_rad - q1 - q2)
            q = np.array([q0, q1, q2, q3, q4], dtype=np.float64)
            if np.all(q >= lo5 - 1e-9) and np.all(q <= hi5 + 1e-9):
                out.append(np.clip(q, lo5, hi5))
        return out

    def solve(self, target_xyz, pitch_rad: float, q4: float, min_wrist_z: float = 0.022) -> Optional[np.ndarray]:
        sols = self.solve_all(target_xyz, pitch_rad, q4, min_wrist_z)
        return sols[0] if sols else None

    def solve_nearest(
        self, target_xyz, pitch_rad: float, q4: float, q_ref, min_wrist_z: float = 0.022
    ) -> Optional[np.ndarray]:
        sols = self.solve_all(target_xyz, pitch_rad, q4, min_wrist_z)
        if not sols:
            return None
        q_ref5 = np.asarray(q_ref, dtype=np.float64)[:5]
        return min(sols, key=lambda q: float(np.linalg.norm(q - q_ref5)))

    def ready_pose(
        self,
        tcp=(0.23, 0.0, 0.14),
        pitch_deg: float = 55.0,
        q4: float = 0.0,
        grip: float = 0.50,
    ) -> np.ndarray:
        q5 = self.solve(np.asarray(tcp, dtype=np.float64), np.radians(pitch_deg), q4)
        if q5 is None:
            raise RuntimeError("ready pose is not reachable")
        return np.concatenate([q5, [grip]])
