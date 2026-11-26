"""SO-101 kinematics helpers for the Advanced Pick-and-Place task.

- FK 기반 측정값: 접근축(approach) pitch, 집게 닫힘축(closing axis) 기울기/수평 방향
- 위치 + pitch 구속 IK (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex 4관절, wrist_roll은 별도 고정)

모든 좌표는 world == base_link (baseframe 원점·단위 회전) 기준이다.
IK는 별도 MjData(scratch)에서 계산하므로 시뮬레이션 상태를 건드리지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
ALL_JOINTS = ARM_JOINTS + ("wrist_roll", "gripper")


@dataclass
class IKResult:
    qpos: np.ndarray          # 4 arm joints
    pos_err_m: float
    pitch_err_deg: float
    iterations: int
    converged: bool
    at_limit: bool


class ArmKinematics:
    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)  # scratch data for FK/IK
        self.jid = {n: int(model.joint(n).id) for n in ALL_JOINTS}
        self.qadr = {n: int(model.jnt_qposadr[self.jid[n]]) for n in ALL_JOINTS}
        self.dadr = {n: int(model.jnt_dofadr[self.jid[n]]) for n in ALL_JOINTS}
        self.site_tcp = int(model.site("gripperframe").id)
        self.arm_qadr = np.array([self.qadr[n] for n in ARM_JOINTS])
        self.arm_dadr = np.array([self.dadr[n] for n in ARM_JOINTS])
        self.arm_range = np.array([model.jnt_range[self.jid[n]] for n in ARM_JOINTS])
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))

    # ------------------------------------------------------------------ FK
    def set_joints(self, q: dict[str, float] | np.ndarray, data: Optional[mujoco.MjData] = None) -> mujoco.MjData:
        d = data if data is not None else self.data
        if isinstance(q, dict):
            for n, v in q.items():
                d.qpos[self.qadr[n]] = v
        else:
            q = np.asarray(q, dtype=np.float64)
            for n, v in zip(ALL_JOINTS, q):
                d.qpos[self.qadr[n]] = v
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        return d

    def approach_axis(self, d: Optional[mujoco.MjData] = None) -> np.ndarray:
        """Unit vector along the wrist_roll axis pointing from the wrist toward the TCP."""
        d = d if d is not None else self.data
        j = self.jid["wrist_roll"]
        axis = np.array(d.xaxis[j])
        to_tcp = np.array(d.site_xpos[self.site_tcp]) - np.array(d.xanchor[j])
        if float(axis @ to_tcp) < 0:
            axis = -axis
        return axis / np.linalg.norm(axis)

    def pitch_deg(self, d: Optional[mujoco.MjData] = None) -> float:
        """Downward angle of the approach axis below horizontal (0 = horizontal, 90 = straight down)."""
        a = self.approach_axis(d)
        return float(np.degrees(np.arcsin(np.clip(-a[2], -1.0, 1.0))))

    def closing_axis(self, d: Optional[mujoco.MjData] = None) -> np.ndarray:
        """Jaw closing direction: perpendicular to the gripper hinge axis and the approach axis."""
        d = d if d is not None else self.data
        h = np.array(d.xaxis[self.jid["gripper"]])
        c = np.cross(h, self.approach_axis(d))
        return c / np.linalg.norm(c)

    def closing_tilt_deg(self, d: Optional[mujoco.MjData] = None) -> float:
        c = self.closing_axis(d)
        return float(np.degrees(np.arcsin(min(1.0, abs(c[2])))))

    def closing_yaw_deg(self, d: Optional[mujoco.MjData] = None) -> float:
        """Horizontal direction of the closing axis, measured from the arm-plane normal (mod 180)."""
        d = d if d is not None else self.data
        pan = float(d.qpos[self.qadr["shoulder_pan"]])
        c = self.closing_axis(d)
        # arm-plane normal at pan: (-sin pan, cos pan, 0)
        n = np.array([-np.sin(pan), np.cos(pan), 0.0])
        t = np.array([np.cos(pan), np.sin(pan), 0.0])
        ang = np.degrees(np.arctan2(c @ t, c @ n))
        return float((ang + 90.0) % 180.0 - 90.0)

    def tcp(self, d: Optional[mujoco.MjData] = None) -> np.ndarray:
        d = d if d is not None else self.data
        return np.array(d.site_xpos[self.site_tcp])

    # ------------------------------------------------------------------ IK
    def solve(
        self,
        target_pos: np.ndarray,
        pitch_deg: float,
        q_init: np.ndarray,
        wrist_roll: float,
        gripper: float = 0.0,
        max_iter: int = 60,
        tol_pos: float = 2e-4,
        tol_pitch_deg: float = 0.2,
        damping: float = 1e-3,
        pitch_weight: float = 0.05,
    ) -> IKResult:
        """Damped least-squares IK for TCP position + approach pitch (4 arm joints)."""
        d = self.data
        q = np.array(q_init, dtype=np.float64).copy()
        target_pos = np.asarray(target_pos, dtype=np.float64)
        pitch_t = np.radians(pitch_deg)
        lo, hi = self.arm_range[:, 0], self.arm_range[:, 1]
        it = 0
        for it in range(1, max_iter + 1):
            for n, v in zip(ARM_JOINTS, q):
                d.qpos[self.qadr[n]] = v
            d.qpos[self.qadr["wrist_roll"]] = wrist_roll
            d.qpos[self.qadr["gripper"]] = gripper
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)
            a = self.approach_axis(d)
            pitch = np.arcsin(np.clip(-a[2], -1.0, 1.0))
            e_pos = target_pos - self.tcp(d)
            e_pitch = pitch_t - pitch
            if np.linalg.norm(e_pos) < tol_pos and abs(np.degrees(e_pitch)) < tol_pitch_deg:
                break
            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, self.site_tcp)
            Jp = self._jacp[:, self.arm_dadr]
            Jr = self._jacr[:, self.arm_dadr]
            # d(pitch)/dt = -(omega x a)_z / cos(pitch)
            cp = max(np.cos(pitch), 1e-3)
            J_pitch = -np.cross(Jr.T, a)[:, 2] / cp
            J = np.vstack([Jp, pitch_weight * J_pitch[None, :]])
            e = np.concatenate([e_pos, [pitch_weight * e_pitch]])
            JJt = J @ J.T + damping ** 2 * np.eye(4)
            dq = J.T @ np.linalg.solve(JJt, e)
            step = np.max(np.abs(dq))
            if step > 0.2:
                dq *= 0.2 / step
            q = np.clip(q + dq, lo, hi)
        # final evaluation
        for n, v in zip(ARM_JOINTS, q):
            d.qpos[self.qadr[n]] = v
        d.qpos[self.qadr["wrist_roll"]] = wrist_roll
        d.qpos[self.qadr["gripper"]] = gripper
        mujoco.mj_kinematics(self.model, d)
        pos_err = float(np.linalg.norm(target_pos - self.tcp(d)))
        pitch_err = float(np.degrees(pitch_t) - self.pitch_deg(d))
        at_limit = bool(np.any(q <= lo + 1e-6) or np.any(q >= hi - 1e-6))
        return IKResult(q, pos_err, pitch_err, it, pos_err < 1e-3 and abs(pitch_err) < 0.5, at_limit)
