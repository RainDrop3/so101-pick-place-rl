#!/usr/bin/env python3
"""ROS 2 Adapter & CLI Runner for SO-101 6-DOF RL Pick-and-Place Deployment.

Supports 3 execution modes:
  --dry-run       : Subscribe live sensors (or sim), run vision + 24D SAC + IK + safety checks,
                    log planned trajectories WITHOUT enabling torque or publishing /joint_targets.
  --sim-loopback  : Pure Python offline MuJoCo loopback (16:9->4:3 EGL + driver speed limit + latency),
                    runs even when rclpy is NOT installed (e.g. inside ~/week12/.venv).
  --real          : Full live ROS 2 execution on 410-lab SO-101 via --driver arm_io | arm_driver.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import yaml

from phase1.kinematics_6d import JOINT_NAMES
from .homography_calib import HSV_COLOR_PRESETS, HomographyCalibrator
from .hybrid_vision import HybridCubeVision
from .policy_controller import (
    DEFAULT_MODEL_XML,
    DEFAULT_POLICY_ZIP,
    DRIVER_PROFILES,
    CommunicationTimeoutError,
    ControllerConfig,
    MuJoCoLoopbackBackend,
    RealPolicyController,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_YAML = REPO_ROOT / "real_deploy" / "config" / "real_deploy.yaml"
DEFAULT_HOMOGRAPHY_YAML = REPO_ROOT / "real_deploy" / "config" / "homography.yaml"


class ROS2RobotBackend:
    """ROS 2 Humble backend compatible with both Week 9 arm_io and Week 6 arm_driver."""

    def __init__(
        self,
        *,
        driver: str = "arm_io",
        cube_class: str = "cube1",
        top_cam_topic: str = "/top_cam",
        debug_image_topic: str = "/real_deploy/debug_image",
        comm_timeout_s: float = 0.5,
        dry_run: bool = False,
    ) -> None:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import qos_profile_sensor_data
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image, JointState
            from std_msgs.msg import Bool, Float32, Float32MultiArray
            from std_srvs.srv import SetBool
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 Python packages (rclpy, cv_bridge, sensor_msgs, std_msgs, std_srvs) "
                "are not available in this environment. Source ROS 2 Humble or use --sim-loopback."
            ) from exc

        if driver not in DRIVER_PROFILES:
            raise ValueError(f"Unsupported driver: {driver}")

        self._rclpy = rclpy
        self._JointState = JointState
        self._Bool = Bool
        self._SetBool = SetBool
        self._bridge = CvBridge()

        self.driver = driver
        self.profile = DRIVER_PROFILES[driver]
        self.comm_timeout_s = float(comm_timeout_s)
        self.dry_run = bool(dry_run)

        if not rclpy.ok():
            rclpy.init()

        self._lock = threading.Lock()
        self._latest_joints: Optional[np.ndarray] = None
        self._last_joint_time: Optional[float] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._yolo_detected = False
        self._yolo_bbox: Optional[list[float]] = None
        self._yolo_conf = 0.0
        self._episode_t0 = time.monotonic()
        self._stop_event = threading.Event()
        self._torque_enabled = False

        node = Node("so101_real_policy_node")
        self._node = node

        # Joint state subscription
        node.create_subscription(
            JointState,
            self.profile["joint_state_topic"],
            self._on_joint_state,
            10,
        )
        # Joint target publisher
        self._target_pub = node.create_publisher(
            JointState,
            self.profile["joint_target_topic"],
            10,
        )
        # Torque interface (arm_io uses SetBool service; arm_driver uses Bool topic)
        if self.profile["torque_mode"] == "service_setbool":
            self._torque_client = node.create_client(SetBool, self.profile["torque_endpoint"])
            self._torque_pub = None
        else:
            self._torque_pub = node.create_publisher(Bool, self.profile["torque_endpoint"], 10)
            self._torque_client = None

        # Top camera & optional Week 7 YOLO topics
        node.create_subscription(Image, top_cam_topic, self._on_top_cam, qos_profile_sensor_data)
        prefix = f"/vision/{cube_class}"
        node.create_subscription(Bool, f"{prefix}/detected", self._on_yolo_detected, 10)
        node.create_subscription(Float32MultiArray, f"{prefix}/bbox", self._on_yolo_bbox, 10)
        node.create_subscription(Float32, f"{prefix}/confidence", self._on_yolo_conf, 10)
        self._debug_pub = node.create_publisher(Image, debug_image_topic, qos_profile_sensor_data)

        # Spin ROS callbacks on a dedicated daemon thread so controller loop stays deterministic
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(node)
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._spin_thread.start()

        node.get_logger().info(
            f"ROS2RobotBackend started | driver={driver} | "
            f"state={self.profile['joint_state_topic']} | target={self.profile['joint_target_topic']} | "
            f"dry_run={self.dry_run}"
        )

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.02)
            except Exception:
                break

    def _on_joint_state(self, msg: Any) -> None:
        if len(msg.name) != len(msg.position):
            return
        mapping = {
            name: float(pos)
            for name, pos in zip(msg.name, msg.position)
            if name in JOINT_NAMES and math.isfinite(float(pos))
        }
        if all(name in mapping for name in JOINT_NAMES):
            ordered = np.array([mapping[name] for name in JOINT_NAMES], dtype=np.float64)
            with self._lock:
                self._latest_joints = ordered
                self._last_joint_time = time.monotonic()

    def _on_top_cam(self, msg: Any) -> None:
        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception:
            return
        with self._lock:
            self._latest_frame = frame

    def _on_yolo_detected(self, msg: Any) -> None:
        with self._lock:
            self._yolo_detected = bool(msg.data)
            if not self._yolo_detected:
                self._yolo_bbox = None

    def _on_yolo_bbox(self, msg: Any) -> None:
        vals = list(msg.data)
        if len(vals) == 4 and all(math.isfinite(float(v)) for v in vals):
            with self._lock:
                self._yolo_bbox = [float(v) for v in vals]

    def _on_yolo_conf(self, msg: Any) -> None:
        with self._lock:
            self._yolo_conf = float(msg.data)

    def wait_for_ready(self, timeout_s: float = 5.0, require_camera: bool = True) -> None:
        """Block until initial joint states (and top_cam frame if required) arrive."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout_s:
            with self._lock:
                has_j = self._latest_joints is not None
                has_c = (not require_camera) or (self._latest_frame is not None)
            if has_j and has_c:
                self._episode_t0 = time.monotonic()
                return
            time.sleep(0.02)
        raise CommunicationTimeoutError(
            f"Timed out waiting for {self.profile['joint_state_topic']}"
            + (" and /top_cam" if require_camera else "")
        )

    def reset_clock(self) -> None:
        self._episode_t0 = time.monotonic()

    def get_time_s(self) -> float:
        return float(time.monotonic() - self._episode_t0)

    def check_watchdog(self) -> None:
        with self._lock:
            last = self._last_joint_time
        if last is None:
            raise CommunicationTimeoutError("No joint state received yet.")
        age = time.monotonic() - last
        if age > self.comm_timeout_s:
            raise CommunicationTimeoutError(
                f"Joint state stale ({age:.3f}s > {self.comm_timeout_s:.3f}s watchdog limit)."
            )

    def get_joint_positions(self) -> np.ndarray:
        self.check_watchdog()
        with self._lock:
            assert self._latest_joints is not None
            return self._latest_joints.copy()

    def send_joint_target(self, q6: np.ndarray, dt_s: float) -> None:
        t_start = time.monotonic()
        if not self.dry_run:
            msg = self._JointState()
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.name = list(JOINT_NAMES)
            msg.position = [float(v) for v in np.asarray(q6, dtype=np.float64).reshape(6)]
            self._target_pub.publish(msg)
        # Keep publishing pace accurate and respect arm_driver 300 ms timeout
        remain = float(dt_s) - (time.monotonic() - t_start)
        if remain > 0.0:
            time.sleep(remain)

    def get_camera_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._latest_frame is None else self._latest_frame.copy()

    def get_yolo_detection(self) -> tuple[bool, Optional[list[float]], float]:
        with self._lock:
            bbox = None if self._yolo_bbox is None else list(self._yolo_bbox)
            return self._yolo_detected, bbox, self._yolo_conf

    def publish_debug_image(self, frame_bgr: np.ndarray) -> None:
        try:
            msg = self._bridge.cv2_to_imgmsg(frame_bgr, encoding="bgr8")
            msg.header.stamp = self._node.get_clock().now().to_msg()
            msg.header.frame_id = "top_camera"
            self._debug_pub.publish(msg)
        except Exception:
            pass

    def enable_torque(self) -> bool:
        if self.dry_run:
            self._node.get_logger().info("[dry-run] Skipping torque ON.")
            return False
        if self.profile["torque_mode"] == "service_setbool":
            assert self._torque_client is not None
            if not self._torque_client.wait_for_service(timeout_sec=3.0):
                raise RuntimeError(f"Torque service {self.profile['torque_endpoint']} unavailable.")
            req = self._SetBool.Request()
            req.data = True
            fut = self._torque_client.call_async(req)
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 3.0:
                time.sleep(0.02)
            if not fut.done() or not fut.result().success:
                msg = fut.result().message if fut.done() else "timeout"
                raise RuntimeError(f"Torque ON failed: {msg}")
            self._torque_enabled = True
            self._node.get_logger().info(f"Torque ON via service: {fut.result().message}")
            return True
        assert self._torque_pub is not None
        self._torque_pub.publish(self._Bool(data=True))
        time.sleep(0.15)
        self._torque_enabled = True
        self._node.get_logger().info("Torque ON published on /safety/torque_enable")
        return True

    def disable_torque(self) -> None:
        if self.dry_run:
            return
        try:
            if self.profile["torque_mode"] == "service_setbool" and self._torque_client is not None:
                if self._torque_client.service_is_ready():
                    req = self._SetBool.Request()
                    req.data = False
                    fut = self._torque_client.call_async(req)
                    t0 = time.monotonic()
                    while not fut.done() and time.monotonic() - t0 < 2.0:
                        time.sleep(0.02)
            elif self._torque_pub is not None:
                self._torque_pub.publish(self._Bool(data=False))
                time.sleep(0.05)
            self._torque_enabled = False
            self._node.get_logger().warning("Servo torque disabled safely.")
        except Exception as exc:
            self._node.get_logger().error(f"Failed to disable torque cleanly: {exc}")

    def close(self) -> None:
        self.disable_torque()
        self._stop_event.set()
        self._spin_thread.join(timeout=1.0)
        self._executor.remove_node(self._node)
        self._node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()


def _load_hsv_ranges_from_config(cfg_raw: dict[str, Any], color_override: Optional[str]) -> tuple[str, list[dict[str, list[int]]]]:
    vcfg = cfg_raw.get("vision", {})
    color = color_override or str(vcfg.get("color", "green"))
    presets = vcfg.get("hsv_presets") or HSV_COLOR_PRESETS
    if color in presets:
        return color, list(presets[color])
    return color, list(HSV_COLOR_PRESETS[color])


def run_sim_loopback_cli(args: argparse.Namespace) -> int:
    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if Path(args.config).is_file() else {}
    ctrl_cfg = (
        ControllerConfig.from_yaml(args.config, driver_override=args.driver)
        if Path(args.config).is_file()
        else ControllerConfig.from_driver(args.driver)
    )
    # Use MuJoCo PD encoder tolerance for offline loopback
    ctrl_cfg.empty_grip_tol_rad = float(cfg_raw.get("empty_grip", {}).get("sim_empty_grip_tol_rad", 0.00004))
    ctrl_cfg.dry_run = bool(args.dry_run)

    backend = MuJoCoLoopbackBackend(
        model_xml_path=DEFAULT_MODEL_XML,
        driver=ctrl_cfg.driver,
        max_vel_rad_s=ctrl_cfg.max_vel_rad_s,
        control_hz=ctrl_cfg.control_hz,
        latency_ms=float(args.latency_ms),
        brightness_range=(0.80, 1.20) if args.perturb_vision else (1.0, 1.0),
        noise_sigma=8.0 if args.perturb_vision else 0.0,
    )
    color, hsv_ranges = _load_hsv_ranges_from_config(cfg_raw, args.color or "green")
    vision = HybridCubeVision(
        homography=backend.homography,
        mode="sim_mock",
        color_name=color,
        hsv_ranges=hsv_ranges,
        multiframe_n=ctrl_cfg.multiframe_n,
        sim_cam=backend.sim_cam,
    )
    controller = RealPolicyController(
        policy_path=args.model,
        model_xml_path=DEFAULT_MODEL_XML,
        vision=vision,
        config=ctrl_cfg,
        logger=lambda m: print(m, flush=True),
    )

    try:
        spawn = backend.reset(seed=int(args.seed))
        print(
            f"[SimLoopback] seed={args.seed} driver={ctrl_cfg.driver} "
            f"spawn=({spawn[0]*1000:.1f}, {spawn[1]*1000:.1f})mm yaw={np.degrees(spawn[2]):+.1f}deg "
            f"dry_run={ctrl_cfg.dry_run}",
            flush=True,
        )
        res = controller.run_episode(backend, dry_run=ctrl_cfg.dry_run)
        print(
            f"[Result] success={res.success} reason={res.reason} elapsed={res.elapsed_time_s:.2f}s "
            f"retries={res.retries} min_mon={res.min_monitor_clear_mm:.1f}mm "
            f"sim={res.sim_metrics}",
            flush=True,
        )
        return 0 if res.success else 1
    finally:
        backend.close()


def run_real_ros2_cli(args: argparse.Namespace) -> int:
    cfg_raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ctrl_cfg = ControllerConfig.from_yaml(args.config, driver_override=args.driver)
    ctrl_cfg.dry_run = bool(args.dry_run)

    homography = HomographyCalibrator.load_yaml(args.homography)
    vcfg = cfg_raw.get("vision", {})
    color, hsv_ranges = _load_hsv_ranges_from_config(cfg_raw, args.color or None)
    vision = HybridCubeVision(
        homography=homography,
        mode=str(args.vision_mode or vcfg.get("mode", "hybrid")),
        color_name=color,
        hsv_ranges=hsv_ranges,
        roi_pad_px=int(vcfg.get("roi_pad_px", 14)),
        latch_min_dxy_m=float(vcfg.get("latch_min_dxy_m", 0.090)),
        latch_min_area_px=float(vcfg.get("latch_min_area_px", 200.0)),
        multiframe_n=int(vcfg.get("multiframe_n", 5)),
        fallback_to_hsv=bool(vcfg.get("fallback_to_hsv", True)),
        spawn_residual_min_area_px=float(cfg_raw.get("empty_grip", {}).get("spawn_residual_min_area_px", 200.0)),
    )

    backend = ROS2RobotBackend(
        driver=ctrl_cfg.driver,
        cube_class=str(vcfg.get("yolo_class_name", "cube1")),
        top_cam_topic=str(vcfg.get("top_cam_topic", "/top_cam")),
        comm_timeout_s=ctrl_cfg.comm_timeout_s,
        dry_run=ctrl_cfg.dry_run,
    )
    controller = RealPolicyController(
        policy_path=args.model,
        model_xml_path=DEFAULT_MODEL_XML,
        vision=vision,
        config=ctrl_cfg,
        logger=lambda m: print(m, flush=True),
    )

    def _sigint_handler(_signum: int, _frame: Any) -> None:
        print("\n[Signal] Interrupt received — disabling torque and shutting down.", flush=True)
        backend.disable_torque()
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _sigint_handler)

    try:
        backend.wait_for_ready(timeout_s=8.0, require_camera=True)
        if not ctrl_cfg.dry_run:
            backend.enable_torque()
        backend.reset_clock()
        res = controller.run_episode(backend, dry_run=ctrl_cfg.dry_run)
        print(
            f"[RealResult] success={res.success} reason={res.reason} elapsed={res.elapsed_time_s:.2f}s "
            f"retries={res.retries} vision_in_target={res.vision_in_target} "
            f"vision_margin={res.vision_margin_mm:+.1f}mm min_mon={res.min_monitor_clear_mm:.1f}mm",
            flush=True,
        )
        if ctrl_cfg.dry_run:
            for seg in res.planned_segments:
                print(
                    f"  [dry-run seg] {seg.name:18s} t_sim={seg.t_sim_s:.2f}s -> t_real={seg.t_real_s:.2f}s "
                    f"min_mon={seg.min_monitor_clear_mm:.1f}mm",
                    flush=True,
                )
        return 0 if res.success else 1
    except KeyboardInterrupt:
        return 130
    finally:
        backend.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SO-101 6-DOF RL Real-World ROS 2 Deployment Node")
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", help="Plan & validate without sending targets")
    mode_grp.add_argument("--sim-loopback", action="store_true", help="Run offline MuJoCo loopback")
    mode_grp.add_argument("--real", action="store_true", help="Run live on real SO-101 via ROS 2")
    p.add_argument("--driver", choices=("arm_io", "arm_driver"), default="arm_io", help="Target hardware driver")
    p.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_YAML))
    p.add_argument("--homography", type=str, default=str(DEFAULT_HOMOGRAPHY_YAML))
    p.add_argument("--model", type=str, default=str(DEFAULT_POLICY_ZIP))
    p.add_argument("--color", type=str, default="", help="Override cube color preset")
    p.add_argument("--vision-mode", choices=("", "hybrid", "hsv_only"), default="")
    p.add_argument("--seed", type=int, default=100, help="Dev seed for --sim-loopback (never use 0..9)")
    p.add_argument("--latency-ms", type=float, default=50.0, help="Sim loopback latency (ms)")
    p.add_argument("--perturb-vision", action="store_true", help="Add +-20%% lighting & sigma=8 noise in sim")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.sim_loopback:
        return run_sim_loopback_cli(args)
    if args.real or args.dry_run:
        return run_real_ros2_cli(args)
    # Default safe mode: offline dry-run loopback
    args.sim_loopback = True
    args.dry_run = True
    return run_sim_loopback_cli(args)


if __name__ == "__main__":
    sys.exit(main())
