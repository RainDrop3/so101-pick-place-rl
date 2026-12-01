"""66D actor observation + vision latch (design spec §3.3 ① and ②).

Pure numpy: inputs are joint encoders `q_meas`, the internal command `q_cmd`,
the vision latch, the previous action and the elapsed time. No MjData, so the
same builder runs in the real-robot controller.
"""

from __future__ import annotations

import numpy as np

from .kinematics import TARGET_XY, WS_HI, WS_LO, SO101Kinematics, lin_norm

ACTOR_LAYOUT: dict[str, slice] = {
    "q_meas": slice(0, 6),
    "dq_meas": slice(6, 12),
    "tcp_xyz": slice(12, 15),
    "pitch": slice(15, 16),
    "ee_yaw_cs": slice(16, 18),
    "cmd_track_err": slice(18, 21),
    "grip_cmd": slice(21, 22),
    "latched_cube_xy": slice(22, 24),
    "latched_cube_yaw4": slice(24, 26),
    "rel_cube_tcp_xy": slice(26, 28),
    "rel_tgt_cube_xy": slice(28, 30),
    "rel_tgt_tcp_xy": slice(30, 32),
    "latch_flag": slice(32, 33),
    "prev_action": slice(33, 39),
    "elapsed_time": slice(39, 40),
    "snap_t1": slice(40, 53),     # snap(t-1)
    "snap_t2": slice(53, 66),     # snap(t-2)
}
CURR_DIM = 40
SNAP_DIM = 13
ACTOR_DIM = 66

_PITCH_LO = float(np.radians(30.0))
_PITCH_HI = float(np.radians(82.0))
_TRACK_DEN = 0.030
_REL_DEN = 0.20
_GRIP_LO, _GRIP_HI = 0.0, 0.65


class VisionLatch:
    """Simulation version of the latch/unlatch rule (§3.3 ②)."""

    def __init__(self, cfg_vision: dict) -> None:
        self.unlatch_xy_m = float(cfg_vision["unlatch_xy_m"])
        self.ready_x_max = float(cfg_vision["ready_x_max"])
        self.ready_z_min = float(cfg_vision["ready_z_min"])
        self.xy = np.zeros(2, dtype=np.float64)
        self.yaw = 0.0
        self.is_latched = False

    def reset(self, meas_xy, meas_yaw) -> None:
        self.xy = np.asarray(meas_xy, dtype=np.float64).reshape(2).copy()
        self.yaw = float(meas_yaw)
        self.is_latched = False

    def can_update(self, tcp_meas, ref_xy) -> bool:
        tcp = np.asarray(tcp_meas, dtype=np.float64)
        d_xy = float(np.linalg.norm(tcp[:2] - np.asarray(ref_xy, dtype=np.float64)[:2]))
        in_ready = (tcp[0] <= self.ready_x_max) and (tcp[2] >= self.ready_z_min)
        return bool(d_xy >= self.unlatch_xy_m or in_ready)

    def update(self, tcp_meas, ref_xy, meas_xy, meas_yaw, *, force: bool = False) -> None:
        if force or self.can_update(tcp_meas, ref_xy):
            self.reset(meas_xy, meas_yaw)
        else:
            self.is_latched = True


class ActorObsBuilder:
    """Builds the 66D actor observation with the 2-step replicate-padded history."""

    def __init__(self, kin: SO101Kinematics, max_vel, dt: float = 0.10, time_limit_s: float = 30.0) -> None:
        self.kin = kin
        self.max_vel = np.asarray(max_vel, dtype=np.float64).reshape(6)
        self.dt = float(dt)
        self.time_limit_s = float(time_limit_s)
        self._q_lo = kin.ranges[:, 0].copy()
        self._q_hi = kin.ranges[:, 1].copy()
        self._q_prev: np.ndarray | None = None
        self._history: list[np.ndarray] = []
        self._last_snap: np.ndarray | None = None

    # ---------------------------------------------------------------- pieces
    def _q_norm(self, q_meas: np.ndarray) -> np.ndarray:
        return lin_norm(q_meas, self._q_lo, self._q_hi)

    @staticmethod
    def _grip_norm(q_cmd: np.ndarray) -> float:
        return float(lin_norm(q_cmd[5], _GRIP_LO, _GRIP_HI))

    def _snap(self, q_meas: np.ndarray, q_cmd: np.ndarray, a_prev: np.ndarray) -> np.ndarray:
        s = np.empty(SNAP_DIM, dtype=np.float64)
        s[0:6] = self._q_norm(q_meas)
        s[6] = self._grip_norm(q_cmd)
        s[7:13] = np.clip(a_prev, -1.0, 1.0)
        return s

    def _current(self, q_meas, q_cmd, latch: "VisionLatch", a_prev, dq_meas, t_s: float) -> np.ndarray:
        kin = self.kin
        c = np.empty(CURR_DIM, dtype=np.float64)
        tcp_meas = kin.fk_tcp(q_meas)
        tcp_cmd = kin.fk_tcp(q_cmd)
        pitch_meas = kin.pitch_of(q_meas)
        psi = kin.ee_yaw(q_meas)
        lxy = latch.xy

        c[0:6] = self._q_norm(q_meas)
        c[6:12] = np.clip((dq_meas / self.dt) / self.max_vel, -1.0, 1.0)
        c[12:15] = lin_norm(tcp_meas, WS_LO, WS_HI)
        c[15] = lin_norm(pitch_meas, _PITCH_LO, _PITCH_HI)
        c[16] = np.cos(psi)
        c[17] = np.sin(psi)
        c[18:21] = np.clip((tcp_cmd - tcp_meas) / _TRACK_DEN, -1.0, 1.0)
        c[21] = self._grip_norm(q_cmd)
        c[22:24] = lin_norm(lxy, WS_LO[:2], WS_HI[:2])
        c[24] = np.cos(4.0 * latch.yaw)
        c[25] = np.sin(4.0 * latch.yaw)
        c[26:28] = np.clip((lxy - tcp_meas[:2]) / _REL_DEN, -1.0, 1.0)
        c[28:30] = np.clip((TARGET_XY - lxy) / _REL_DEN, -1.0, 1.0)
        c[30:32] = np.clip((TARGET_XY - tcp_meas[:2]) / _REL_DEN, -1.0, 1.0)
        c[32] = 1.0 if latch.is_latched else -1.0
        c[33:39] = np.clip(a_prev, -1.0, 1.0)
        c[39] = np.clip(2.0 * (float(t_s) / self.time_limit_s) - 1.0, -1.0, 1.0)
        return c

    def _assemble(self, curr: np.ndarray) -> np.ndarray:
        obs = np.concatenate([curr, self._history[0], self._history[1]])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    # ------------------------------------------------------------------ API
    def reset(self, q_meas, q_cmd, latch: VisionLatch) -> np.ndarray:
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(6).copy()
        q_cmd = np.asarray(q_cmd, dtype=np.float64).reshape(6)
        zeros6 = np.zeros(6, dtype=np.float64)
        snap0 = self._snap(q_meas, q_cmd, zeros6)
        self._history = [snap0.copy(), snap0.copy()]
        self._last_snap = snap0.copy()
        self._q_prev = q_meas
        curr = self._current(q_meas, q_cmd, latch, zeros6, zeros6, 0.0)
        return self._assemble(curr)

    def step(self, q_meas, q_cmd, latch: VisionLatch, a_prev, t_s: float) -> np.ndarray:
        if self._last_snap is None or self._q_prev is None:
            raise RuntimeError("ActorObsBuilder.step() called before reset()")
        q_meas = np.asarray(q_meas, dtype=np.float64).reshape(6).copy()
        q_cmd = np.asarray(q_cmd, dtype=np.float64).reshape(6)
        a_prev = np.clip(np.asarray(a_prev, dtype=np.float64).reshape(6), -1.0, 1.0)

        self._history = [self._last_snap, self._history[0]]
        dq = q_meas - self._q_prev
        curr = self._current(q_meas, q_cmd, latch, a_prev, dq, t_s)
        obs = self._assemble(curr)
        self._last_snap = self._snap(q_meas, q_cmd, a_prev)
        self._q_prev = q_meas
        return obs
