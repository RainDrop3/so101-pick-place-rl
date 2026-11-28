"""ROS-independent 24D SAC Policy Controller, velocity-limited min-jerk planner, and empty-grip recovery.

Guarantees 1:1 observation parity with PickPlaceSkill6DEnv._build_actor_obs(),
enforces actor-only 24D isolation at startup, scales min-jerk durations to respect
arm_io / arm_driver joint velocity limits, and autonomously recovers from empty grasps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

import mujoco
import numpy as np
import yaml

from phase1.kinematics_6d import (
    CUBE_CENTER_Z,
    CUBE_HALF,
    JOINT_NAMES,
    SPAWN_X,
    SPAWN_Y,
    SURFACE_Z,
    TARGET_XY,
    SO101AnalyticalIK,
    SceneMonitor,
    min_jerk,
    yaw_mod_90,
)
from phase2.final_policy import load_policy_cpu, predict_actor_only, verify_actor_isolation
from .homography_calib import HomographyCalibrator, calibrate_from_mujoco_camera
from .hybrid_vision import HybridCubeVision, MuJoCoStretchedTopCam, VisionDetection

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_XML = REPO_ROOT / "models" / "pick_place_scene.xml"
DEFAULT_POLICY_ZIP = REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip"

# Exact hardware driver profiles matching docs/lecture Week 9 (arm_io) and Week 6 (arm_driver).
DRIVER_PROFILES: dict[str, dict[str, Any]] = {
    "arm_io": {
        "joint_state_topic": "/real/joint_states",
        "joint_target_topic": "/joint_targets",
        "torque_mode": "service_setbool",
        "torque_endpoint": "/robot/set_torque",
        "publish_hz": 20.0,
        "control_hz": 30.0,
        "command_timeout_ms": 0.0,
        "max_vel_rad_s": [0.35, 0.35, 0.35, 0.45, 0.55, 0.60],
    },
    "arm_driver": {
        "joint_state_topic": "/joint_states",
        "joint_target_topic": "/joint_targets",
        "torque_mode": "topic_bool",
        "torque_endpoint": "/safety/torque_enable",
        "publish_hz": 50.0,
        "control_hz": 50.0,
        "command_timeout_ms": 300.0,
        "max_vel_rad_s": [1.0, 1.0, 1.0, 1.5, 2.0, 2.0],
    },
}


class SafetyViolationError(RuntimeError):
    """Raised when a planned or measured state violates safety bounds."""


class CommunicationTimeoutError(RuntimeError):
    """Raised when robot joint state heartbeat exceeds watchdog timeout."""


class SO101KinematicsFK:
    """Exact FK, analytical 6-DOF IK, joint limits, and monitor clearance checker."""

    def __init__(self, model_xml_path: str | Path = DEFAULT_MODEL_XML) -> None:
        self.model_xml_path = Path(model_xml_path).resolve()
        self.model = mujoco.MjModel.from_xml_path(str(self.model_xml_path))
        self._fk_data = mujoco.MjData(self.model)
        self.ik = SO101AnalyticalIK(self.model)
        self.mon = SceneMonitor(self.model)
        q_r5, _ = self.ik.solve_with_pitch_clamp(np.array([0.23, 0.0, 0.14]), 55.0, 0.0)
        assert q_r5 is not None
        self.q_ready = np.concatenate([q_r5, [0.50]]).astype(np.float64)

    def fk_tcp(self, q6: np.ndarray) -> np.ndarray:
        """Compute exact gripperframe site world XYZ (m) from 6 joint angles (rad)."""
        q = np.asarray(q6, dtype=np.float64).reshape(6)
        self._fk_data.qpos[self.ik.qadrs] = q
        mujoco.mj_kinematics(self.model, self._fk_data)
        return self._fk_data.site_xpos[self.mon.sid_tcp].copy()

    def min_monitor_clearance_mm(self, q6: np.ndarray) -> float:
        """Compute exact minimum AABB clearance (mm) from robot links to monitor_collision."""
        q = np.asarray(q6, dtype=np.float64).reshape(6)
        self._fk_data.qpos[self.ik.qadrs] = q
        mujoco.mj_kinematics(self.model, self._fk_data)
        return self.mon.min_monitor_clearance_mm(self._fk_data)

    def check_target_safe(
        self,
        q6: np.ndarray,
        *,
        min_monitor_clearance_mm: float = 15.0,
        limit_margin_rad: float = 1e-6,
    ) -> tuple[bool, str, float]:
        """Validate finiteness, joint limit_rad, and monitor collision clearance."""
        q = np.asarray(q6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q)):
            return False, "Non-finite joint target", 0.0
        lo, hi = self.ik.ranges[:, 0], self.ik.ranges[:, 1]
        for i, name in enumerate(JOINT_NAMES):
            if q[i] < lo[i] - limit_margin_rad or q[i] > hi[i] + limit_margin_rad:
                return (
                    False,
                    f"Joint {name}={q[i]:.4f} out of limit [{lo[i]:.4f}, {hi[i]:.4f}]",
                    0.0,
                )
        clear_mm = self.min_monitor_clearance_mm(np.clip(q, lo, hi))
        if clear_mm < min_monitor_clearance_mm:
            return (
                False,
                f"Monitor clearance {clear_mm:.1f} mm < limit {min_monitor_clearance_mm:.1f} mm",
                clear_mm,
            )
        return True, "ok", clear_mm


def build_actor_obs_24d(
    *,
    q_meas: np.ndarray,
    ik_ranges: np.ndarray,
    tcp_xyz: np.ndarray,
    latched_xy: np.ndarray,
    latched_yaw: float,
    q_cmd_grip: float,
    is_latched: bool,
    phase: int,
    elapsed_time_s: float,
    surface_z_m: float = SURFACE_Z,
) -> np.ndarray:
    """Build the exact 24D real-world actor observation vector (1:1 parity with PickPlaceSkill6DEnv)."""
    q = np.asarray(q_meas, dtype=np.float64).reshape(6)
    ranges = np.asarray(ik_ranges, dtype=np.float64).reshape(6, 2)
    lo, hi = ranges[:, 0], ranges[:, 1]
    q_norm = 2.0 * (q - lo) / np.maximum(hi - lo, 1e-9) - 1.0

    tcp = np.asarray(tcp_xyz, dtype=np.float64).reshape(3)
    ws_lo = np.array([0.15, -0.15, surface_z_m], dtype=np.float64)
    ws_hi = np.array([0.45, 0.15, surface_z_m + 0.22], dtype=np.float64)
    tcp_norm = 2.0 * (tcp - ws_lo) / (ws_hi - ws_lo) - 1.0

    lxy = np.asarray(latched_xy, dtype=np.float64).reshape(2)
    cube_xy_norm = 2.0 * (lxy - ws_lo[:2]) / (ws_hi[:2] - ws_lo[:2]) - 1.0
    yaw4 = np.array([np.cos(4.0 * float(latched_yaw)), np.sin(4.0 * float(latched_yaw))], dtype=np.float64)
    rel_cube_tcp = np.clip((lxy - tcp[:2]) / 0.20, -1.0, 1.0)
    rel_tgt_cube = np.clip((TARGET_XY - lxy) / 0.20, -1.0, 1.0)

    grip_err = float(np.clip((q[5] - float(q_cmd_grip)) / 0.05, -1.0, 1.0))
    latch_flag = 1.0 if is_latched else -1.0
    phase_oh = np.zeros(4, dtype=np.float64)
    if 0 <= int(phase) < 4:
        phase_oh[int(phase)] = 1.0
    t_norm = float(np.clip(float(elapsed_time_s) / 30.0, 0.0, 1.0)) * 2.0 - 1.0

    obs = np.concatenate([
        q_norm,
        tcp_norm,
        cube_xy_norm,
        yaw4,
        rel_cube_tcp,
        rel_tgt_cube,
        [grip_err, latch_flag],
        phase_oh,
        [t_norm],
    ])
    return np.clip(obs, -1.0, 1.0).astype(np.float32)


def compute_velocity_limited_duration(
    q_start: np.ndarray,
    q_end: np.ndarray,
    t_sim_s: float,
    max_vel_rad_s: np.ndarray,
    *,
    linear_grip: bool = False,
    safety_factor: float = 0.85,
) -> float:
    """Expand segment duration so min-jerk peak velocity stays below safety_factor * max_vel.

    Peak derivative of min_jerk(u) = 10u^3 - 15u^4 + 6u^5 is 1.875 at u = 0.5.
    """
    qs = np.asarray(q_start, dtype=np.float64).reshape(6)
    qe = np.asarray(q_end, dtype=np.float64).reshape(6)
    vmax = np.maximum(np.asarray(max_vel_rad_s, dtype=np.float64).reshape(6), 1e-4)
    sf = float(np.clip(safety_factor, 0.1, 1.0))
    dq = np.abs(qe - qs)
    t_arm = float(np.max(1.875 * dq[:5] / (sf * vmax[:5])))
    grip_coeff = 1.0 if linear_grip else 1.875
    t_grip = float(grip_coeff * dq[5] / (sf * vmax[5]))
    return float(max(float(t_sim_s), t_arm, t_grip))


def generate_min_jerk_trajectory(
    q_start: np.ndarray,
    q_end: np.ndarray,
    duration_s: float,
    control_hz: float,
    *,
    linear_grip: bool = False,
    ranges: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Generate (N, 6) joint trajectory sampled at control_hz."""
    qs = np.asarray(q_start, dtype=np.float64).reshape(6)
    qe = np.asarray(q_end, dtype=np.float64).reshape(6)
    n_steps = max(1, int(round(float(duration_s) * float(control_hz))))
    traj = np.empty((n_steps, 6), dtype=np.float64)
    for k in range(1, n_steps + 1):
        u = k / n_steps
        s_arm = min_jerk(u)
        s_grip = u if linear_grip else s_arm
        traj[k - 1, :5] = (1.0 - s_arm) * qs[:5] + s_arm * qe[:5]
        traj[k - 1, 5] = (1.0 - s_grip) * qs[5] + s_grip * qe[5]
    if ranges is not None:
        traj = np.clip(traj, ranges[:, 0], ranges[:, 1])
    return traj


@dataclass
class ControllerConfig:
    driver: str = "arm_driver"
    control_hz: float = 50.0
    max_vel_rad_s: tuple[float, ...] = (1.0, 1.0, 1.0, 1.5, 2.0, 2.0)
    vel_safety_factor: float = 0.85
    surface_z_offset_m: float = 0.0
    multiframe_n: int = 5
    # Empty-grip detection & autonomous re-grasp
    empty_grip_use_encoder: bool = True
    empty_grip_tol_rad: float = 0.00004  # Sim default (MuJoCo PD); real STS3215 tuned in YAML
    empty_grip_use_vision: bool = True
    max_retries: int = 2
    max_retry_elapsed_s: float = 20.0
    # Timing & safety limits
    time_budget_s: float = 30.0
    hold_duration_s: float = 2.0
    min_monitor_clearance_mm: float = 15.0
    comm_timeout_s: float = 0.5
    dry_run: bool = False

    @classmethod
    def from_driver(cls, driver: str, **overrides: Any) -> "ControllerConfig":
        if driver not in DRIVER_PROFILES:
            raise ValueError(f"Unknown driver profile: {driver}")
        prof = DRIVER_PROFILES[driver]
        base = {
            "driver": driver,
            "control_hz": float(prof["control_hz"]),
            "max_vel_rad_s": tuple(float(v) for v in prof["max_vel_rad_s"]),
        }
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_yaml(cls, path: str | Path, *, driver_override: Optional[str] = None) -> "ControllerConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        drv_cfg = raw.get("driver", {})
        driver = driver_override or str(drv_cfg.get("default", "arm_driver"))
        prof = DRIVER_PROFILES[driver]
        drv_specific = (drv_cfg.get("profiles") or {}).get(driver, {})
        ctrl = raw.get("controller", {})
        eg = raw.get("empty_grip", {})
        safety = raw.get("safety", {})
        max_vel = drv_specific.get("max_vel_rad_s", prof["max_vel_rad_s"])
        return cls(
            driver=driver,
            control_hz=float(drv_specific.get("control_hz", prof["control_hz"])),
            max_vel_rad_s=tuple(float(v) for v in max_vel),
            vel_safety_factor=float(ctrl.get("vel_safety_factor", 0.85)),
            surface_z_offset_m=float(ctrl.get("surface_z_offset_m", 0.0)),
            multiframe_n=int(raw.get("vision", {}).get("multiframe_n", 5)),
            empty_grip_use_encoder=bool(eg.get("use_encoder", True)),
            empty_grip_tol_rad=float(eg.get("empty_grip_tol_rad", 0.015)),
            empty_grip_use_vision=bool(eg.get("use_vision", True)),
            max_retries=int(eg.get("max_retries", 2)),
            max_retry_elapsed_s=float(eg.get("max_retry_elapsed_s", 20.0)),
            time_budget_s=float(ctrl.get("time_budget_s", 30.0)),
            hold_duration_s=float(ctrl.get("hold_duration_s", 2.0)),
            min_monitor_clearance_mm=float(safety.get("min_monitor_clearance_mm", 15.0)),
            comm_timeout_s=float(safety.get("comm_timeout_s", 0.5)),
            dry_run=bool(ctrl.get("dry_run", False)),
        )


@dataclass
class PlannedSegment:
    name: str
    q_start: np.ndarray
    q_end: np.ndarray
    t_sim_s: float
    t_real_s: float
    linear_grip: bool
    min_monitor_clear_mm: float


@dataclass
class EpisodeResult:
    success: bool
    reason: str
    elapsed_time_s: float
    retries: int
    empty_grip_events: list[dict[str, Any]] = field(default_factory=list)
    phase_actions: list[dict[str, Any]] = field(default_factory=list)
    planned_segments: list[PlannedSegment] = field(default_factory=list)
    min_monitor_clear_mm: float = 999.0
    vision_in_target: bool = False
    vision_margin_mm: float = -99.0
    sim_metrics: dict[str, Any] = field(default_factory=dict)


class RobotBackend(Protocol):
    """Abstract robot & camera backend (implemented by ROS2RobotBackend and MuJoCoLoopbackBackend)."""

    def get_joint_positions(self) -> np.ndarray: ...
    def get_time_s(self) -> float: ...
    def check_watchdog(self) -> None: ...
    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None: ...
    def get_camera_frame(self) -> Optional[np.ndarray]: ...
    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]: ...
    def publish_debug_image(self, frame_bgr: np.ndarray) -> None: ...
    def enable_torque(self) -> bool: ...
    def disable_torque(self) -> None: ...


class RealPolicyController:
    """Closed-loop 4-step 6D SAC controller with velocity scaling, safety checks, and empty-grip recovery."""

    def __init__(
        self,
        *,
        policy_path: str | Path = DEFAULT_POLICY_ZIP,
        model_xml_path: str | Path = DEFAULT_MODEL_XML,
        vision: HybridCubeVision,
        config: Optional[ControllerConfig] = None,
        logger: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or ControllerConfig()
        self.vision = vision
        self.kin = SO101KinematicsFK(model_xml_path)
        self.ik = self.kin.ik
        self.log = logger or (lambda msg: None)

        self.policy = load_policy_cpu(policy_path)
        self.isolation_report = verify_actor_isolation(self.policy, n_checks=16)
        self.log(
            f"[Policy] Loaded {Path(policy_path).name} on CPU | "
            f"critic_sens={self.isolation_report['max_critic_sensitivity']:.1e}, "
            f"actor_dim={self.isolation_report['actor_input_dim']}, "
            f"actor_LN={self.isolation_report['actor_layernorms']}"
        )

        self._q_cmd = self.kin.q_ready.copy()
        self._phase = 0
        self._pick_pitch_deg = 75.0
        self._pick_q4 = 0.0
        self._grasp_tcp = np.array([0.30, 0.0, 0.01], dtype=np.float64)
        self._place_tcp = np.array([0.39, 0.0, 0.02], dtype=np.float64)
        self._place_pitch_deg = 50.0
        self._place_q4 = 0.0
        self._g_close_cmd = 0.05
        self._min_mon_clear_mm = 999.0
        self._sim_equiv_time_s = 0.0

    @property
    def surface_z(self) -> float:
        return float(SURFACE_Z + self.config.surface_z_offset_m)

    def build_obs(self, q_meas: np.ndarray, elapsed_time_s: float) -> np.ndarray:
        """Build 24D real-world actor observation strictly from joint encoders + FK + latched vision."""
        tcp = self.kin.fk_tcp(q_meas)
        return build_actor_obs_24d(
            q_meas=q_meas,
            ik_ranges=self.ik.ranges,
            tcp_xyz=tcp,
            latched_xy=self.vision.latch.latched_xy,
            latched_yaw=self.vision.latch.latched_yaw,
            q_cmd_grip=float(self._q_cmd[5]),
            is_latched=self.vision.latch.is_latched,
            phase=self._phase,
            elapsed_time_s=elapsed_time_s,
            surface_z_m=self.surface_z,
        )

    def _capture_multiframe_observation(
        self,
        backend: RobotBackend,
        *,
        force: bool,
        n_frames: Optional[int] = None,
    ) -> VisionDetection:
        n = max(1, int(self.config.multiframe_n if n_frames is None else n_frames))
        frames: list[np.ndarray] = []
        bboxes: list[Optional[list[float]]] = []
        ydets: list[bool] = []
        yconfs: list[float] = []
        dt_poll = 1.0 / max(self.config.control_hz, 20.0)
        for i in range(n):
            backend.check_watchdog()
            frame = backend.get_camera_frame()
            if frame is not None:
                ydet, bbox, yconf = backend.get_yolo_detection()
                frames.append(frame)
                bboxes.append(bbox)
                ydets.append(ydet)
                yconfs.append(yconf)
            if i + 1 < n and not self.config.dry_run:
                # Hold current command while collecting multi-frame samples
                backend.send_joint_target(self._q_cmd, dt_poll)
        if not frames:
            det = VisionDetection(detected=False, mode_used="no_frame")
        else:
            det = self.vision.detect_multiframe(
                frames, yolo_bboxes=bboxes, yolo_detected_flags=ydets, yolo_confs=yconfs
            )
        tcp_xy = self.kin.fk_tcp(backend.get_joint_positions())[:2]
        self.vision.update_latch(det, tcp_xy, force=force)
        if frames:
            overlay = self.vision.draw_debug_overlay(
                frames[-1], det, phase=self._phase, tcp_xy=tcp_xy
            )
            backend.publish_debug_image(overlay)
        return det

    def _refresh_single_vision(self, backend: RobotBackend, *, force: bool = False) -> VisionDetection:
        frame = backend.get_camera_frame()
        if frame is None:
            det = VisionDetection(detected=False, mode_used="no_frame")
        else:
            ydet, bbox, yconf = backend.get_yolo_detection()
            det = self.vision.detect(frame, yolo_bbox=bbox, yolo_detected=ydet, yolo_conf=yconf)
        tcp_xy = self.kin.fk_tcp(backend.get_joint_positions())[:2]
        self.vision.update_latch(det, tcp_xy, force=force)
        if frame is not None:
            overlay = self.vision.draw_debug_overlay(frame, det, phase=self._phase, tcp_xy=tcp_xy)
            backend.publish_debug_image(overlay)
        return det

    def _execute_segment(
        self,
        backend: RobotBackend,
        name: str,
        q_start: np.ndarray,
        q_end: np.ndarray,
        t_sim_s: float,
        *,
        linear_grip: bool = False,
        dry_run: bool = False,
        segments_log: list[PlannedSegment],
    ) -> None:
        qs = np.clip(np.asarray(q_start, dtype=np.float64).reshape(6), self.ik.ranges[:, 0], self.ik.ranges[:, 1])
        qe = np.clip(np.asarray(q_end, dtype=np.float64).reshape(6), self.ik.ranges[:, 0], self.ik.ranges[:, 1])

        t_real_s = compute_velocity_limited_duration(
            qs,
            qe,
            t_sim_s,
            np.asarray(self.config.max_vel_rad_s, dtype=np.float64),
            linear_grip=linear_grip,
            safety_factor=self.config.vel_safety_factor,
        )
        traj = generate_min_jerk_trajectory(
            qs,
            qe,
            t_real_s,
            self.config.control_hz,
            linear_grip=linear_grip,
            ranges=self.ik.ranges,
        )

        # Pre-flight safety validation across trajectory samples
        seg_min_clear = 999.0
        sample_stride = max(1, len(traj) // 8)
        check_indices = list(range(0, len(traj), sample_stride))
        if (len(traj) - 1) not in check_indices:
            check_indices.append(len(traj) - 1)
        for idx in check_indices:
            ok, msg, clr = self.kin.check_target_safe(
                traj[idx], min_monitor_clearance_mm=self.config.min_monitor_clearance_mm
            )
            seg_min_clear = min(seg_min_clear, clr)
            if not ok:
                raise SafetyViolationError(f"[{name}] {msg}")

        self._min_mon_clear_mm = min(self._min_mon_clear_mm, seg_min_clear)
        segments_log.append(
            PlannedSegment(
                name=name,
                q_start=qs.copy(),
                q_end=qe.copy(),
                t_sim_s=float(t_sim_s),
                t_real_s=float(t_real_s),
                linear_grip=linear_grip,
                min_monitor_clear_mm=seg_min_clear,
            )
        )

        if dry_run:
            self._q_cmd = qe.copy()
            self._sim_equiv_time_s += float(t_sim_s)
            return

        dt = t_real_s / len(traj)
        for q_wp in traj:
            backend.check_watchdog()
            self._q_cmd = q_wp.copy()
            backend.send_joint_target(self._q_cmd, dt)
        self._sim_equiv_time_s += float(t_sim_s)

    def _detect_empty_grip(self, backend: RobotBackend) -> tuple[bool, dict[str, Any]]:
        """Detect failed/empty grasp after Step 1 lift via gripper encoder and/or top-view vision."""
        q_meas = backend.get_joint_positions()
        q5_meas = float(q_meas[5])
        q5_diff = q5_meas - float(self._g_close_cmd)
        encoder_empty = bool(
            self.config.empty_grip_use_encoder
            and (q5_meas < self._g_close_cmd + self.config.empty_grip_tol_rad)
        )

        vision_empty = False
        spawn_area = 0.0
        spawn_xy = None
        if self.config.empty_grip_use_vision:
            frame = backend.get_camera_frame()
            if frame is not None:
                ydet, bbox, _ = backend.get_yolo_detection()
                vision_empty, sdet = self.vision.check_cube_in_spawn(
                    frame, yolo_bbox=bbox, yolo_detected=ydet
                )
                spawn_area = float(sdet.contour_area_px)
                if sdet.detected:
                    spawn_xy = (round(sdet.x_m, 4), round(sdet.y_m, 4))

        is_empty = bool(encoder_empty or vision_empty)
        diag = {
            "is_empty": is_empty,
            "encoder_empty": encoder_empty,
            "vision_empty": vision_empty,
            "q5_meas_rad": round(q5_meas, 5),
            "g_close_cmd_rad": round(float(self._g_close_cmd), 5),
            "q5_diff_rad": round(q5_diff, 5),
            "spawn_residual_area_px": round(spawn_area, 1),
            "spawn_residual_xy": spawn_xy,
            "elapsed_time_s": round(backend.get_time_s(), 3),
        }
        return is_empty, diag

    def run_episode(
        self,
        backend: RobotBackend,
        *,
        dry_run: Optional[bool] = None,
        move_to_ready_first: bool = True,
        phase_hook: Optional[Callable[[int, int], None]] = None,
    ) -> EpisodeResult:
        """Execute full 4-step 6D SAC pick-and-place with autonomous empty-grip recovery."""
        is_dry = self.config.dry_run if dry_run is None else bool(dry_run)
        segments_log: list[PlannedSegment] = []
        phase_actions: list[dict[str, Any]] = []
        empty_grip_events: list[dict[str, Any]] = []
        retries = 0
        self._min_mon_clear_mm = 999.0
        self._sim_equiv_time_s = 0.0
        self.vision.reset_latch()

        try:
            backend.check_watchdog()
            q_init = backend.get_joint_positions()
            self._q_cmd = q_init.copy()

            if move_to_ready_first and float(np.max(np.abs(q_init - self.kin.q_ready))) > 1e-3:
                self._execute_segment(
                    backend, "move_to_ready", self._q_cmd, self.kin.q_ready, 0.80,
                    dry_run=is_dry, segments_log=segments_log,
                )
                self._sim_equiv_time_s = 0.0

            # Initial multi-frame median vision observation at unoccluded ready pose
            self._phase = 0
            init_det = self._capture_multiframe_observation(backend, force=True)
            if not init_det.detected:
                return EpisodeResult(
                    success=False,
                    reason="initial_cube_not_detected",
                    elapsed_time_s=backend.get_time_s(),
                    retries=retries,
                    planned_segments=segments_log,
                    min_monitor_clear_mm=self._min_mon_clear_mm,
                )

            attempt = 0
            while True:
                # ==================== STEP 0: 6D Pick Pose & Open Width ====================
                self._phase = 0
                obs0 = self.build_obs(backend.get_joint_positions(), self._sim_equiv_time_s)
                a0 = np.clip(predict_actor_only(self.policy, obs0).astype(np.float64), -1.0, 1.0)
                phase_actions.append({"attempt": attempt, "phase": 0, "action": [round(float(x), 4) for x in a0]})

                dx_pick = float(a0[0] * 0.008)
                dy_pick = float(a0[1] * 0.008)
                dz_pick = float(a0[2] * 0.003)
                pitch_tgt = float(np.clip(75.0 + a0[3] * 6.0, 68.0, 81.0))
                droll_pick = float(np.radians(a0[4] * 10.0))
                g_open = float(0.51 + a0[5] * 0.07)

                obs_xyz = np.array([
                    self.vision.latch.latched_xy[0] + dx_pick,
                    self.vision.latch.latched_xy[1] + dy_pick,
                    self.surface_z + CUBE_HALF + dz_pick,
                ], dtype=np.float64)
                ym90 = yaw_mod_90(self.vision.latch.latched_yaw) + droll_pick

                q0_est = float(-np.arctan2(obs_xyz[1] - self.ik.p_pan[1], obs_xyz[0] - self.ik.p_pan[0]))
                p_cur = pitch_tgt
                q_grasp5 = None
                grasp_tcp = obs_xyz.copy()
                for _ in range(4):
                    pr = np.radians(p_cur)
                    q4 = self.ik.roll_for_closing_yaw(q0_est, pr, ym90)
                    c_axis = self.ik.closing_axis_world(q0_est, pr, q4)
                    tcp_t = obs_xyz - 0.020 * c_axis
                    tcp_t[2] = max(tcp_t[2], self.surface_z + 0.0085)
                    q_sol, p_used = self.ik.solve_with_pitch_clamp(tcp_t, pitch_tgt, q4)
                    if q_sol is None:
                        break
                    q_grasp5 = q_sol
                    p_cur = p_used
                    q0_est = float(q_sol[0])
                    grasp_tcp = tcp_t

                if q_grasp5 is None:
                    return EpisodeResult(
                        success=False,
                        reason="ik_unreachable_pick",
                        elapsed_time_s=backend.get_time_s(),
                        retries=retries,
                        empty_grip_events=empty_grip_events,
                        phase_actions=phase_actions,
                        planned_segments=segments_log,
                        min_monitor_clear_mm=self._min_mon_clear_mm,
                    )

                self._pick_pitch_deg = p_cur
                self._pick_q4 = float(q_grasp5[4])
                self._grasp_tcp = grasp_tcp.copy()

                a_pick = self.ik.approach_axis_world(float(q_grasp5[0]), np.radians(p_cur))
                pre_tcp = grasp_tcp - 0.055 * a_pick
                pre_tcp[2] = max(pre_tcp[2], self.surface_z + 0.065)
                q_pre5, _ = self.ik.solve_with_pitch_clamp(pre_tcp, p_cur, self._pick_q4)
                if q_pre5 is None:
                    q_pre5 = self.kin.q_ready[:5].copy()

                q_pre = np.concatenate([q_pre5, [g_open]])
                q_desc = np.concatenate([q_grasp5, [g_open]])

                self._execute_segment(backend, f"a{attempt}_s0_pre", self._q_cmd, q_pre, 0.40, dry_run=is_dry, segments_log=segments_log)
                self._execute_segment(backend, f"a{attempt}_s0_desc", q_pre, q_desc, 0.45, dry_run=is_dry, segments_log=segments_log)
                self._execute_segment(backend, f"a{attempt}_s0_settle", q_desc, q_desc, 0.05, dry_run=is_dry, segments_log=segments_log)
                self._phase = 1
                self._refresh_single_vision(backend, force=False)
                if phase_hook is not None:
                    phase_hook(0, attempt)

                # ==================== STEP 1: Continuous Gripper Close & Lift ====================
                obs1 = self.build_obs(backend.get_joint_positions(), self._sim_equiv_time_s)
                a1 = np.clip(predict_actor_only(self.policy, obs1).astype(np.float64), -1.0, 1.0)
                phase_actions.append({"attempt": attempt, "phase": 1, "action": [round(float(x), 4) for x in a1]})

                g_close = float(0.05 + a1[0] * 0.05)
                close_dur = float(0.35 + a1[1] * 0.15)
                lift_dz = float(0.062 + a1[2] * 0.012)
                lift_dx = float(a1[3] * 0.004)
                lift_dy = float(a1[4] * 0.004)
                lift_dur = float(0.50 + a1[5] * 0.10)
                self._g_close_cmd = g_close

                q_start1 = self._q_cmd.copy()
                q_closed = q_start1.copy()
                q_closed[5] = g_close
                self._execute_segment(backend, f"a{attempt}_s1_close", q_start1, q_closed, close_dur, linear_grip=True, dry_run=is_dry, segments_log=segments_log)
                self._execute_segment(backend, f"a{attempt}_s1_hold", q_closed, q_closed, 0.15, linear_grip=True, dry_run=is_dry, segments_log=segments_log)

                lift_tcp = self._grasp_tcp + np.array([lift_dx, lift_dy, lift_dz])
                q_lift5, _ = self.ik.solve_with_pitch_clamp(lift_tcp, self._pick_pitch_deg, self._pick_q4)
                if q_lift5 is None:
                    q_lift5 = q_closed[:5].copy()
                q_lift = np.concatenate([q_lift5, [g_close]])
                self._execute_segment(backend, f"a{attempt}_s1_lift", q_closed, q_lift, lift_dur, dry_run=is_dry, segments_log=segments_log)
                self._execute_segment(backend, f"a{attempt}_s1_lift_settle", q_lift, q_lift, 0.10, dry_run=is_dry, segments_log=segments_log)

                if phase_hook is not None:
                    phase_hook(1, attempt)

                # --- Empty-Grip Detection & Autonomous Re-Grasp Recovery ---
                if not is_dry:
                    is_empty, eg_diag = self._detect_empty_grip(backend)
                    if is_empty:
                        empty_grip_events.append(eg_diag)
                        self.log(f"[Recovery] Empty grip detected on attempt {attempt}: {eg_diag}")
                        if retries < self.config.max_retries and backend.get_time_s() < self.config.max_retry_elapsed_s:
                            retries += 1
                            attempt += 1
                            q_open_rec = self._q_cmd.copy()
                            q_open_rec[5] = 0.50
                            self._execute_segment(
                                backend, f"r{retries}_open", self._q_cmd, q_open_rec, 0.20,
                                linear_grip=True, dry_run=is_dry, segments_log=segments_log,
                            )
                            self._execute_segment(
                                backend, f"r{retries}_ready", q_open_rec, self.kin.q_ready, 0.55,
                                dry_run=is_dry, segments_log=segments_log,
                            )
                            self._execute_segment(
                                backend, f"r{retries}_settle", self.kin.q_ready, self.kin.q_ready, 0.08,
                                dry_run=is_dry, segments_log=segments_log,
                            )
                            self._phase = 0
                            self._sim_equiv_time_s = 0.0
                            re_det = self._capture_multiframe_observation(backend, force=True)
                            self.log(
                                f"[Recovery] Re-observed cube at ({re_det.x_m*1000:.1f}, {re_det.y_m*1000:.1f}) mm, "
                                f"yaw={np.degrees(re_det.yaw_mod_90_rad):+.1f} deg, detected={re_det.detected}"
                            )
                            if not re_det.detected:
                                return EpisodeResult(
                                    success=False,
                                    reason="recovery_cube_not_detected",
                                    elapsed_time_s=backend.get_time_s(),
                                    retries=retries,
                                    empty_grip_events=empty_grip_events,
                                    phase_actions=phase_actions,
                                    planned_segments=segments_log,
                                    min_monitor_clear_mm=self._min_mon_clear_mm,
                                )
                            continue
                        return EpisodeResult(
                            success=False,
                            reason="empty_grip_exhausted",
                            elapsed_time_s=backend.get_time_s(),
                            retries=retries,
                            empty_grip_events=empty_grip_events,
                            phase_actions=phase_actions,
                            planned_segments=segments_log,
                            min_monitor_clear_mm=self._min_mon_clear_mm,
                        )

                self._phase = 2
                self._refresh_single_vision(backend, force=False)
                break

            # ==================== STEP 2: 6D Transport & Lower to Soft-Drop ====================
            obs2 = self.build_obs(backend.get_joint_positions(), self._sim_equiv_time_s)
            a2 = np.clip(predict_actor_only(self.policy, obs2).astype(np.float64), -1.0, 1.0)
            phase_actions.append({"attempt": attempt, "phase": 2, "action": [round(float(x), 4) for x in a2]})

            dx_place = float(-0.006 + a2[0] * 0.008)
            dy_place = float(a2[1] * 0.008)
            z_clear = float(0.009 + a2[2] * 0.005)
            pitch_place_tgt = float(50.5 + a2[3] * 4.5)
            droll_place = float(np.radians(a2[4] * 10.0))
            trans_dur = float(0.85 + a2[5] * 0.20)

            q0_p_est = float(-np.arctan2(TARGET_XY[1] - self.ik.p_pan[1], TARGET_XY[0] - self.ik.p_pan[0]))
            q4_place = self.ik.roll_for_closing_yaw(q0_p_est, np.radians(pitch_place_tgt), droll_place)
            c_place = self.ik.closing_axis_world(q0_p_est, np.radians(pitch_place_tgt), q4_place)

            high_cube = np.array([TARGET_XY[0] + dx_place, TARGET_XY[1] + dy_place, self.surface_z + CUBE_HALF + 0.055])
            high_tcp = high_cube - 0.0130 * c_place
            q_high5, pitch_high = self.ik.solve_with_pitch_clamp(high_tcp, pitch_place_tgt, q4_place)
            if q_high5 is None:
                q_high5 = self._q_cmd[:5].copy()
                pitch_high = pitch_place_tgt
            q_high = np.concatenate([q_high5, [self._g_close_cmd]])

            q_mid = 0.5 * (self._q_cmd + q_high)
            self._execute_segment(backend, "s2_trans_mid", self._q_cmd, q_mid, 0.5 * trans_dur, dry_run=is_dry, segments_log=segments_log)
            self._execute_segment(backend, "s2_trans_high", q_mid, q_high, 0.5 * trans_dur, dry_run=is_dry, segments_log=segments_log)

            tilt_rad = abs(np.radians(self._pick_pitch_deg - pitch_high))
            half_vert = CUBE_HALF * (np.cos(tilt_rad) + np.sin(tilt_rad))
            place_cube = np.array([
                TARGET_XY[0] + dx_place,
                TARGET_XY[1] + dy_place,
                self.surface_z + half_vert + z_clear,
            ])
            c_place_exact = self.ik.closing_axis_world(float(q_high5[0]), np.radians(pitch_high), q4_place)
            place_tcp = place_cube - 0.0130 * c_place_exact
            place_tcp[2] = max(place_tcp[2], self.surface_z + 0.0080)

            q_place5, pitch_place = self.ik.solve_with_pitch_clamp(place_tcp, pitch_high, q4_place)
            if q_place5 is None:
                q_place5 = q_high5.copy()
                pitch_place = pitch_high
            q_place = np.concatenate([q_place5, [self._g_close_cmd]])

            self._execute_segment(backend, "s2_lower", q_high, q_place, 0.45, dry_run=is_dry, segments_log=segments_log)
            self._execute_segment(backend, "s2_settle", q_place, q_place, 0.10, dry_run=is_dry, segments_log=segments_log)

            self._place_tcp = place_tcp.copy()
            self._place_pitch_deg = pitch_place
            self._place_q4 = q4_place
            self._phase = 3
            self._refresh_single_vision(backend, force=False)
            if phase_hook is not None:
                phase_hook(2, attempt)

            # ==================== STEP 3: Soft-Drop Micro-Open, Retreat & 2.0s Hold ====================
            obs3 = self.build_obs(backend.get_joint_positions(), self._sim_equiv_time_s)
            a3 = np.clip(predict_actor_only(self.policy, obs3).astype(np.float64), -1.0, 1.0)
            phase_actions.append({"attempt": attempt, "phase": 3, "action": [round(float(x), 4) for x in a3]})

            g_rel = float(0.30 + a3[0] * 0.08)
            open_dur = float(0.10 + a3[1] * 0.05)
            ret_neg_a = float(0.060 + a3[2] * 0.020)
            ret_up_z = float(0.028 + a3[3] * 0.017)
            ret_dur = float(0.35 + a3[4] * 0.10)
            wait_s = float((a3[5] + 1.0) * 0.03)

            q_start3 = self._q_cmd.copy()
            q_open = q_start3.copy()
            q_open[5] = g_rel

            a_place = self.ik.approach_axis_world(float(q_start3[0]), np.radians(self._place_pitch_deg))
            ret_tcp = self._place_tcp - ret_neg_a * a_place + np.array([0.0, 0.0, ret_up_z])
            q_ret5, _ = self.ik.solve_with_pitch_clamp(ret_tcp, self._place_pitch_deg, self._place_q4)
            if q_ret5 is None:
                q_ret5 = self.kin.q_ready[:5].copy()
            q_ret = np.concatenate([q_ret5, [g_rel]])

            self._execute_segment(backend, "s3_open", q_start3, q_open, open_dur, linear_grip=True, dry_run=is_dry, segments_log=segments_log)
            if wait_s > 0.004:
                self._execute_segment(backend, "s3_wait", q_open, q_open, wait_s, dry_run=is_dry, segments_log=segments_log)
            self._execute_segment(backend, "s3_retreat", q_open, q_ret, ret_dur, dry_run=is_dry, segments_log=segments_log)

            # Hold steady for >= 2.0 s (+0.2 s settle margin) while keeping driver heartbeat alive
            hold_total_s = self.config.hold_duration_s + 0.25
            self._execute_segment(backend, "s3_hold_2s", q_ret, q_ret, hold_total_s, dry_run=is_dry, segments_log=segments_log)
            self._phase = 4

            # Post-release visual verification overlay
            vis_in_tgt = False
            vis_margin = -99.0
            frame = backend.get_camera_frame()
            if frame is not None:
                ydet, bbox, _ = backend.get_yolo_detection()
                vis_in_tgt, vis_margin, fdet = self.vision.check_cube_in_target(
                    frame, yolo_bbox=bbox, yolo_detected=ydet
                )
                status = f"TARGET={'IN' if vis_in_tgt else 'OUT'} ({vis_margin:+.1f}mm)"
                overlay = self.vision.draw_debug_overlay(
                    frame, fdet, phase=4, tcp_xy=self.kin.fk_tcp(backend.get_joint_positions())[:2], status_text=status
                )
                backend.publish_debug_image(overlay)

            elapsed = backend.get_time_s()
            within_time = elapsed <= self.config.time_budget_s
            if is_dry:
                est_total_s = sum(seg.t_real_s for seg in segments_log)
                return EpisodeResult(
                    success=est_total_s <= self.config.time_budget_s,
                    reason="dry_run_ok" if est_total_s <= self.config.time_budget_s else "dry_run_over_30s",
                    elapsed_time_s=est_total_s,
                    retries=retries,
                    empty_grip_events=empty_grip_events,
                    phase_actions=phase_actions,
                    planned_segments=segments_log,
                    min_monitor_clear_mm=self._min_mon_clear_mm,
                    vision_in_target=vis_in_tgt,
                    vision_margin_mm=vis_margin,
                )

            sim_metrics: dict[str, Any] = {}
            if hasattr(backend, "evaluate_sim_result"):
                sim_metrics = backend.evaluate_sim_result()
                success = bool(sim_metrics["is_success"])
                reason = str(sim_metrics["reason"])
            else:
                success = bool(within_time and vis_in_tgt)
                reason = "success_2s_hold" if success else ("timeout_30s" if not within_time else "vision_target_check_failed")

            return EpisodeResult(
                success=success,
                reason=reason,
                elapsed_time_s=elapsed,
                retries=retries,
                empty_grip_events=empty_grip_events,
                phase_actions=phase_actions,
                planned_segments=segments_log,
                min_monitor_clear_mm=self._min_mon_clear_mm,
                vision_in_target=vis_in_tgt,
                vision_margin_mm=vis_margin,
                sim_metrics=sim_metrics,
            )

        except (SafetyViolationError, CommunicationTimeoutError) as exc:
            self.log(f"[ABORT] {exc}")
            if not is_dry:
                backend.disable_torque()
            return EpisodeResult(
                success=False,
                reason=f"aborted:{type(exc).__name__}:{exc}",
                elapsed_time_s=backend.get_time_s(),
                retries=retries,
                empty_grip_events=empty_grip_events,
                phase_actions=phase_actions,
                planned_segments=segments_log,
                min_monitor_clear_mm=self._min_mon_clear_mm,
            )


class MuJoCoLoopbackBackend:
    """PC offline closed-loop MuJoCo backend with 16:9->4:3 EGL cam, driver velocity clamp & latency."""

    def __init__(
        self,
        *,
        model_xml_path: str | Path = DEFAULT_MODEL_XML,
        driver: str = "arm_driver",
        max_vel_rad_s: Optional[tuple[float, ...]] = None,
        control_hz: Optional[float] = None,
        latency_ms: float = 50.0,
        brightness_range: tuple[float, float] = (0.80, 1.20),
        noise_sigma: float = 8.0,
        cube_height_offset_m: float = 0.015,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_path(str(Path(model_xml_path).resolve()))
        self.data = mujoco.MjData(self.model)
        self.ik = SO101AnalyticalIK(self.model)
        self.mon = SceneMonitor(self.model)

        prof = DRIVER_PROFILES[driver]
        self.driver = driver
        self.control_hz = float(prof["control_hz"] if control_hz is None else control_hz)
        self.max_vel_rad_s = np.asarray(
            prof["max_vel_rad_s"] if max_vel_rad_s is None else max_vel_rad_s, dtype=np.float64
        )
        self.latency_ms = float(latency_ms)
        self._delay_steps = int(round((self.latency_ms * 1e-3) / self.model.opt.timestep))

        q_r5, _ = self.ik.solve_with_pitch_clamp(np.array([0.23, 0.0, 0.14]), 55.0, 0.0)
        assert q_r5 is not None
        self.q_ready = np.concatenate([q_r5, [0.50]]).astype(np.float64)

        mujoco.mj_forward(self.model, self.data)
        self.homography = calibrate_from_mujoco_camera(
            self.model, self.data, cube_height_offset_m=cube_height_offset_m
        )
        self.sim_cam = MuJoCoStretchedTopCam(
            self.model,
            capture_wh=(1280, 720),
            output_wh=(640, 480),
            brightness_range=brightness_range,
            noise_sigma=noise_sigma,
        )

        self._driver_cmd = self.q_ready.copy()
        self._cmd_queue: deque[np.ndarray] = deque([self.q_ready.copy()] * max(1, self._delay_steps))
        self._has_lifted = False
        self._any_abnormal_col = False
        self._monitor_hit = False
        self._min_mon_clear_mm = 999.0
        self._hold_time_s = 0.0
        self._max_hold_time_s = 0.0
        self._hold_accum_s = 0.0
        self._robot_cube_in_window = False
        self._spawn = (0.30, 0.0, 0.0)
        self.last_debug_image: Optional[np.ndarray] = None
        self.torque_enabled = False
        self._step_counter = 0

    def reset(self, seed: int) -> tuple[float, float, float]:
        rng = np.random.default_rng(seed)
        sx = float(rng.uniform(*SPAWN_X))
        sy = float(rng.uniform(*SPAWN_Y))
        syaw = float(rng.uniform(-np.pi, np.pi))
        self._spawn = (sx, sy, syaw)
        self.sim_cam.set_rng(seed * 31 + 7)

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.ik.qadrs] = self.q_ready
        self.data.ctrl[self.ik.act_ids] = self.q_ready
        hy = 0.5 * syaw
        self.data.qpos[self.mon.cube_qadr : self.mon.cube_qadr + 7] = (
            sx, sy, CUBE_CENTER_Z, np.cos(hy), 0.0, 0.0, np.sin(hy)
        )
        self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.data.time = 0.0

        self._driver_cmd = self.q_ready.copy()
        self._cmd_queue = deque([self.q_ready.copy()] * max(1, self._delay_steps))
        self._has_lifted = False
        self._any_abnormal_col = False
        self._monitor_hit = False
        self._min_mon_clear_mm = 999.0
        self._hold_time_s = 0.0
        self._max_hold_time_s = 0.0
        self._hold_accum_s = 0.0
        self._robot_cube_in_window = False
        self._step_counter = 0
        self.torque_enabled = True
        return self._spawn

    def perturb_cube_xy(self, dx_m: float, dy_m: float) -> None:
        """Perturb cube position on the work surface (used for empty-grip recovery testing)."""
        self.data.qpos[self.mon.cube_qadr] += float(dx_m)
        self.data.qpos[self.mon.cube_qadr + 1] += float(dy_m)
        self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_joint_positions(self) -> np.ndarray:
        return self.data.qpos[self.ik.qadrs].copy()

    def get_time_s(self) -> float:
        return float(self.data.time)

    def check_watchdog(self) -> None:
        return None

    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None:
        """Apply realistic driver velocity clamp + latency queue + MuJoCo physics stepping."""
        target = np.clip(np.asarray(q6, dtype=np.float64).reshape(6), self.ik.ranges[:, 0], self.ik.ranges[:, 1])
        # Emulate arm_io / arm_driver per-tick velocity rate limiter
        max_step = self.max_vel_rad_s * float(dt_s)
        diff = target - self._driver_cmd
        self._driver_cmd = self._driver_cmd + np.clip(diff, -max_step, max_step)

        n_sub = max(1, int(round(float(dt_s) / self.model.opt.timestep)))
        for _ in range(n_sub):
            if self._delay_steps <= 0:
                self.data.ctrl[self.ik.act_ids] = self._driver_cmd
            else:
                self._cmd_queue.append(self._driver_cmd.copy())
                if len(self._cmd_queue) > self._delay_steps:
                    self.data.ctrl[self.ik.act_ids] = self._cmd_queue.popleft()
                else:
                    self.data.ctrl[self.ik.act_ids] = self._cmd_queue[0]

            mujoco.mj_step(self.model, self.data)
            self._step_counter += 1

            c = self.mon.contacts(self.data)
            if c["robot_cube"]:
                self._robot_cube_in_window = True
            if c["robot_obstacle"]:
                self._any_abnormal_col = True
            if c["monitor_hit"]:
                self._monitor_hit = True

            if self._step_counter % 15 == 0:
                mc = self.mon.min_monitor_clearance_mm(self.data)
                if mc < self._min_mon_clear_mm:
                    self._min_mon_clear_mm = mc

            # Track lift achievement (both jaws + bottom >= 25 mm above surface)
            if not self._has_lifted and c["fixed"] and c["moving"]:
                if self.mon.cube_bottom_above_surface(self.data) >= 0.025:
                    self._has_lifted = True

            # Strict 2.0s hold tracking sampled every 0.05 s (25 steps)
            self._hold_accum_s += self.model.opt.timestep
            if self._hold_accum_s >= 0.05 - 1e-9:
                margin_now = self.mon.target_margin_mm(self.data)
                resting_now = self.mon.resting_on_floor(self.data)
                sep_now = float(
                    np.linalg.norm(
                        self.data.site_xpos[self.mon.sid_tcp] - self.data.xpos[self.mon.cube_bid]
                    )
                ) >= 0.035
                released_now = (not self._robot_cube_in_window) and sep_now
                if self._has_lifted and margin_now >= 0.0 and resting_now and released_now:
                    self._hold_time_s += self._hold_accum_s
                    if self._hold_time_s > self._max_hold_time_s:
                        self._max_hold_time_s = self._hold_time_s
                else:
                    self._hold_time_s = 0.0
                self._hold_accum_s = 0.0
                self._robot_cube_in_window = False

    def get_camera_frame(self) -> Optional[np.ndarray]:
        return self.sim_cam.render_bgr(self.data, apply_perturbation=True)

    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]:
        return False, None, 0.0

    def publish_debug_image(self, frame_bgr: np.ndarray) -> None:
        self.last_debug_image = frame_bgr

    def enable_torque(self) -> bool:
        self.torque_enabled = True
        return True

    def disable_torque(self) -> None:
        self.torque_enabled = False

    def evaluate_sim_result(self) -> dict[str, Any]:
        margin_mm = self.mon.target_margin_mm(self.data)
        final_yaw = abs(float(np.degrees(yaw_mod_90(self.mon.cube_yaw(self.data)))))
        elapsed = float(self.data.time)
        within_time = elapsed <= 30.0
        held_2s = self._max_hold_time_s >= 2.0 - 1e-6
        success = bool(self._has_lifted and held_2s and within_time)
        if success:
            reason = "success_2s_hold"
        elif not self._has_lifted:
            reason = "never_lifted"
        elif not within_time:
            reason = "timeout_30s"
        elif margin_mm < 0.0:
            reason = "outside_target_square"
        else:
            reason = "hold_incomplete"
        return {
            "is_success": success,
            "reason": reason,
            "margin_mm": round(margin_mm, 3),
            "final_abs_ym90_deg": round(final_yaw, 3),
            "max_hold_time_s": round(self._max_hold_time_s, 3),
            "elapsed_time_s": round(elapsed, 3),
            "abnormal_collision": bool(self._any_abnormal_col),
            "monitor_hit": bool(self._monitor_hit),
            "min_monitor_clear_mm": round(self._min_mon_clear_mm, 2),
            "has_lifted": bool(self._has_lifted),
            "spawn": self._spawn,
        }

    def close(self) -> None:
        self.sim_cam.close()
