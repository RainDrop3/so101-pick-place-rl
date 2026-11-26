"""Sim-to-Real compatible 29D observation builder for Advanced Pick-and-Place.

Every feature is obtainable on the real robot from:
- 6 joint encoders (STS3215) + forward kinematics (EEF XYZ)
- Top camera 2D cube center (base_link XY) and yaw
- Internal controller state (TCP target, gripper latch, previous action)

No privileged MuJoCo contact flags or ground-truth cube_z are exposed to the policy.
"""

from __future__ import annotations

from typing import Any

from gymnasium import spaces
import numpy as np


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

OBSERVATION_GROUP_SIZES = {
    "joint_positions": 6,        # 6 normalized joint angles (incl. gripper)
    "eef_base_xyz": 3,           # normalized EEF position in base_link
    "tcp_target_minus_eef": 3,   # controller tracking error (scaled by 0.05 m)
    "gripper_state_proxy": 2,    # [latch_closed, encoder_holding_proxy]
    "cube_base_xy": 2,           # normalized cube XY from top camera
    "cube_minus_eef_xy": 2,      # relative XY EEF -> cube
    "target_minus_cube_xy": 2,   # relative XY cube -> target (0.390, 0.000)
    "target_minus_eef_xy": 2,    # relative XY EEF -> target
    "cube_yaw_4fold": 2,         # [cos(4*yaw), sin(4*yaw)] (90-deg cube symmetry)
    "eef_z_above_surface": 1,    # EEF height above work surface (0..0.20 m)
    "previous_action": 4,        # last 4D action
}
OBSERVATION_SIZE = sum(OBSERVATION_GROUP_SIZES.values())


class PickPlaceObservationBuilder:
    """Build a 29D Box(-1, 1) float32 policy observation."""

    def __init__(
        self,
        joint_ranges: np.ndarray | None = None,
        ws_low: np.ndarray | None = None,
        ws_high: np.ndarray | None = None,
    ) -> None:
        self.joint_ranges = (
            np.asarray(joint_ranges, dtype=np.float64)
            if joint_ranges is not None
            else np.tile(np.array([-np.pi, np.pi]), (6, 1))
        )
        self.ws_low = (
            np.asarray(ws_low, dtype=np.float64)
            if ws_low is not None
            else np.array([0.15, -0.15, 0.0])
        )
        self.ws_high = (
            np.asarray(ws_high, dtype=np.float64)
            if ws_high is not None
            else np.array([0.45, 0.15, 0.20])
        )
        self.space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32
        )

    @staticmethod
    def _normalize(value: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
        return 2.0 * (value - low) / np.maximum(high - low, 1.0e-9) - 1.0

    def reset(self) -> None:
        pass

    def build(self, state: dict[str, Any]) -> np.ndarray:
        joints = np.asarray(state["joint_qpos"], dtype=np.float64)
        eef_xyz = np.asarray(state["eef_xyz"], dtype=np.float64)
        tcp_target = np.asarray(state["tcp_target"], dtype=np.float64)
        cube_xy = np.asarray(state["cube_xy"], dtype=np.float64)
        target_xy = np.asarray(state["target_xy"], dtype=np.float64)
        cube_yaw = float(state["cube_yaw"])
        prev_action = np.asarray(state["previous_action"], dtype=np.float64)
        grip_latch_closed = bool(state["grip_latch_closed"])
        grip_qpos = float(joints[5])
        eef_z_above = float(state["eef_z_above_surface"])

        joint_norm = self._normalize(
            joints, self.joint_ranges[:, 0], self.joint_ranges[:, 1]
        )
        eef_norm = self._normalize(eef_xyz, self.ws_low, self.ws_high)
        tcp_err = np.clip((tcp_target - eef_xyz) / 0.05, -1.0, 1.0)

        # Encoder-only grasp proxy: commanded closed AND stalled above empty close (-0.17 rad)
        holding_proxy = 1.0 if (grip_latch_closed and grip_qpos > -0.05) else -1.0
        grip_state = np.array(
            [1.0 if grip_latch_closed else -1.0, holding_proxy], dtype=np.float64
        )

        cube_xy_norm = self._normalize(cube_xy, self.ws_low[:2], self.ws_high[:2])
        cube_minus_eef = np.clip((cube_xy - eef_xyz[:2]) / 0.20, -1.0, 1.0)
        target_minus_cube = np.clip((target_xy - cube_xy) / 0.20, -1.0, 1.0)
        target_minus_eef = np.clip((target_xy - eef_xyz[:2]) / 0.20, -1.0, 1.0)
        yaw_4fold = np.array(
            [np.cos(4.0 * cube_yaw), np.sin(4.0 * cube_yaw)], dtype=np.float64
        )
        eef_z_norm = np.array([2.0 * np.clip(eef_z_above / 0.20, 0.0, 1.0) - 1.0])

        vec = np.concatenate((
            joint_norm,
            eef_norm,
            tcp_err,
            grip_state,
            cube_xy_norm,
            cube_minus_eef,
            target_minus_cube,
            target_minus_eef,
            yaw_4fold,
            eef_z_norm,
            prev_action,
        ))
        if vec.shape != (OBSERVATION_SIZE,):
            raise RuntimeError(f"unexpected observation shape: {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise RuntimeError("observation contains NaN or infinity")
        return np.clip(vec, -1.0, 1.0).astype(np.float32)
