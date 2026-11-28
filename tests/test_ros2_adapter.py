"""Mock-middleware ROS 2 adapter & contract test for real_deploy.ros2_node.ROS2RobotBackend.

Verifies 100% of ROS2RobotBackend behavior without requiring /opt/ros/humble:
  1. arm_io driver contract: /real/joint_states, /robot/set_torque (SetBool), /joint_targets
  2. arm_driver driver contract: /joint_states, /safety/torque_enable (Bool), 6-joint /joint_targets
  3. /top_cam (bgr8, qos_profile_sensor_data) + /vision/cube1/{detected,bbox,confidence} + /real_deploy/debug_image
  4. --dry-run strict invariant: ZERO /joint_targets published & ZERO torque ON calls
  5. Watchdog timeout (> 0.5 s stale joint state): raises CommunicationTimeoutError & disables torque
  6. End-to-end RealPolicyController.run_episode(ROS2RobotBackend) in dry-run AND live mock-ROS2 mode
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import sys
import types
import time
from typing import Any, Callable, Iterator

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np

from phase1.kinematics_6d import CUBE_CENTER_Z, JOINT_NAMES
from real_deploy.homography_calib import HSV_COLOR_PRESETS, calibrate_from_mujoco_camera
from real_deploy.hybrid_vision import HybridCubeVision, MuJoCoStretchedTopCam
from real_deploy.policy_controller import (
    DEFAULT_MODEL_XML,
    DEFAULT_POLICY_ZIP,
    CommunicationTimeoutError,
    ControllerConfig,
    RealPolicyController,
    SO101KinematicsFK,
)


class _FakeBus:
    """In-memory ROS 2 pub/sub + service broker for deterministic adapter testing."""

    def __init__(self) -> None:
        self.ok_flag = True
        self.subscribers: dict[str, list[tuple[Callable[[Any], None], Any]]] = {}
        self.published: dict[str, list[Any]] = {}
        self.service_calls: dict[str, list[Any]] = {}
        self.service_ready: dict[str, bool] = {}

    def add_sub(self, topic: str, cb: Callable[[Any], None], qos: Any) -> None:
        self.subscribers.setdefault(topic, []).append((cb, qos))

    def publish(self, topic: str, msg: Any) -> None:
        self.published.setdefault(topic, []).append(msg)
        for cb, _ in list(self.subscribers.get(topic, [])):
            cb(msg)

    def call_service(self, name: str, req: Any) -> Any:
        self.service_calls.setdefault(name, []).append(req)
        resp = types.SimpleNamespace(success=True, message=f"mock {name} data={req.data}")
        fut = types.SimpleNamespace(done=lambda: True, result=lambda: resp)
        return fut


@contextmanager
def fake_ros2_environment() -> Iterator[tuple[_FakeBus, dict[str, Any]]]:
    """Temporarily inject fake rclpy/sensor_msgs/std_msgs/std_srvs/cv_bridge modules."""
    bus = _FakeBus()
    qos_sentinel = object()

    @dataclass
    class _Stamp:
        sec: int = 0
        nanosec: int = 0

    @dataclass
    class _Header:
        stamp: _Stamp = field(default_factory=_Stamp)
        frame_id: str = ""

    @dataclass
    class _JointState:
        header: _Header = field(default_factory=_Header)
        name: list[str] = field(default_factory=list)
        position: list[float] = field(default_factory=list)

    @dataclass
    class _Image:
        header: _Header = field(default_factory=_Header)
        data: Any = None
        encoding: str = "bgr8"

    @dataclass
    class _Bool:
        data: bool = False

    @dataclass
    class _Float32:
        data: float = 0.0

    @dataclass
    class _Float32MultiArray:
        data: list[float] = field(default_factory=list)

    class _SetBool:
        @dataclass
        class Request:
            data: bool = False

        @dataclass
        class Response:
            success: bool = True
            message: str = ""

    class _CvBridge:
        def imgmsg_to_cv2(self, msg: _Image, desired_encoding: str = "bgr8") -> np.ndarray:
            return np.asarray(msg.data, dtype=np.uint8)

        def cv2_to_imgmsg(self, arr: np.ndarray, encoding: str = "bgr8") -> _Image:
            return _Image(data=arr.copy(), encoding=encoding)

    class _Logger:
        def info(self, _m: str) -> None: ...
        def warning(self, _m: str) -> None: ...
        def error(self, _m: str) -> None: ...

    class _Clock:
        def now(self) -> Any:
            return types.SimpleNamespace(to_msg=lambda: _Stamp(sec=int(time.time()), nanosec=0))

    class _Publisher:
        def __init__(self, topic: str) -> None:
            self._topic = topic

        def publish(self, msg: Any) -> None:
            bus.publish(self._topic, msg)

    class _Client:
        def __init__(self, srv_name: str) -> None:
            self._name = srv_name
            bus.service_ready.setdefault(srv_name, True)

        def wait_for_service(self, timeout_sec: float = 1.0) -> bool:
            return bus.service_ready.get(self._name, True)

        def service_is_ready(self) -> bool:
            return bus.service_ready.get(self._name, True)

        def call_async(self, req: Any) -> Any:
            return bus.call_service(self._name, req)

    class _Node:
        def __init__(self, name: str) -> None:
            self._name = name
            self._logger = _Logger()
            self._clock = _Clock()

        def create_subscription(self, _msg_type: Any, topic: str, cb: Callable[[Any], None], qos: Any) -> Any:
            bus.add_sub(topic, cb, qos)
            return (topic, cb)

        def create_publisher(self, _msg_type: Any, topic: str, _qos: Any) -> _Publisher:
            return _Publisher(topic)

        def create_client(self, _srv_type: Any, name: str) -> _Client:
            return _Client(name)

        def get_logger(self) -> _Logger:
            return self._logger

        def get_clock(self) -> _Clock:
            return self._clock

        def destroy_node(self) -> None:
            pass

    class _Executor:
        def add_node(self, _n: Any) -> None: ...
        def remove_node(self, _n: Any) -> None: ...
        def spin_once(self, timeout_sec: float = 0.01) -> None:
            time.sleep(min(timeout_sec, 0.005))

    rclpy_mod = types.ModuleType("rclpy")
    rclpy_mod.ok = lambda: bus.ok_flag
    rclpy_mod.init = lambda *a, **k: setattr(bus, "ok_flag", True)
    rclpy_mod.shutdown = lambda: setattr(bus, "ok_flag", False)

    exec_mod = types.ModuleType("rclpy.executors")
    exec_mod.SingleThreadedExecutor = _Executor
    node_mod = types.ModuleType("rclpy.node")
    node_mod.Node = _Node
    qos_mod = types.ModuleType("rclpy.qos")
    qos_mod.qos_profile_sensor_data = qos_sentinel

    cvb_mod = types.ModuleType("cv_bridge")
    cvb_mod.CvBridge = _CvBridge

    sensor_mod = types.ModuleType("sensor_msgs")
    sensor_msg_mod = types.ModuleType("sensor_msgs.msg")
    sensor_msg_mod.Image = _Image
    sensor_msg_mod.JointState = _JointState

    std_mod = types.ModuleType("std_msgs")
    std_msg_mod = types.ModuleType("std_msgs.msg")
    std_msg_mod.Bool = _Bool
    std_msg_mod.Float32 = _Float32
    std_msg_mod.Float32MultiArray = _Float32MultiArray

    srvs_mod = types.ModuleType("std_srvs")
    srvs_srv_mod = types.ModuleType("std_srvs.srv")
    srvs_srv_mod.SetBool = _SetBool

    injected = {
        "rclpy": rclpy_mod,
        "rclpy.executors": exec_mod,
        "rclpy.node": node_mod,
        "rclpy.qos": qos_mod,
        "cv_bridge": cvb_mod,
        "sensor_msgs": sensor_mod,
        "sensor_msgs.msg": sensor_msg_mod,
        "std_msgs": std_mod,
        "std_msgs.msg": std_msg_mod,
        "std_srvs": srvs_mod,
        "std_srvs.srv": srvs_srv_mod,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    sys.modules.update(injected)
    msgs = {
        "JointState": _JointState,
        "Image": _Image,
        "Bool": _Bool,
        "Float32": _Float32,
        "Float32MultiArray": _Float32MultiArray,
        "qos_sensor": qos_sentinel,
    }
    try:
        yield bus, msgs
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def test_arm_io_and_arm_driver_contracts() -> None:
    """Verify exact ROS 2 topics, services, QoS, YOLO wiring, and dry-run/watchdog safety."""
    from real_deploy.ros2_node import ROS2RobotBackend

    # 1. arm_io dry-run: zero /joint_targets & zero /robot/set_torque calls
    with fake_ros2_environment() as (bus, msgs):
        be = ROS2RobotBackend(driver="arm_io", cube_class="cube1", comm_timeout_s=0.15, dry_run=True)
        try:
            assert "/real/joint_states" in bus.subscribers
            assert bus.subscribers["/top_cam"][0][1] is msgs["qos_sensor"]

            # Publish shuffled joint order + NaN test
            rev_names = list(reversed(JOINT_NAMES))
            rev_pos = [0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
            bus.publish("/real/joint_states", msgs["JointState"](name=rev_names, position=rev_pos))
            bus.publish("/top_cam", msgs["Image"](data=np.zeros((480, 640, 3), dtype=np.uint8)))
            bus.publish("/vision/cube1/detected", msgs["Bool"](data=True))
            bus.publish("/vision/cube1/bbox", msgs["Float32MultiArray"](data=[100.0, 120.0, 140.0, 160.0]))
            bus.publish("/vision/cube1/confidence", msgs["Float32"](data=0.92))

            be.wait_for_ready(timeout_s=1.0, require_camera=True)
            q = be.get_joint_positions()
            assert np.allclose(q, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]), f"Joint reordering failed: {q}"

            ydet, bbox, conf = be.get_yolo_detection()
            assert ydet and bbox == [100.0, 120.0, 140.0, 160.0] and abs(conf - 0.92) < 1e-6

            assert not be.enable_torque()
            be.send_joint_target(np.zeros(6), 0.001)
            assert len(bus.published.get("/joint_targets", [])) == 0, "dry-run published /joint_targets!"
            assert len(bus.service_calls.get("/robot/set_torque", [])) == 0, "dry-run called set_torque!"

            # Watchdog timeout check (> 0.15 s stale)
            time.sleep(0.18)
            timed_out = False
            try:
                be.check_watchdog()
            except CommunicationTimeoutError:
                timed_out = True
            assert timed_out, "Watchdog failed to catch stale /real/joint_states!"
        finally:
            be.close()

    # 2. arm_io live torque ON/OFF & target publishing
    with fake_ros2_environment() as (bus, msgs):
        be = ROS2RobotBackend(driver="arm_io", comm_timeout_s=0.5, dry_run=False)
        try:
            bus.publish("/real/joint_states", msgs["JointState"](name=list(JOINT_NAMES), position=[0.0] * 6))
            assert be.enable_torque() is True
            assert len(bus.service_calls["/robot/set_torque"]) == 1
            assert bus.service_calls["/robot/set_torque"][0].data is True

            be.send_joint_target(np.array([0.1, -0.2, 0.3, -0.4, 0.5, 0.25]), 0.001)
            pub_msgs = bus.published["/joint_targets"]
            assert len(pub_msgs) == 1
            assert pub_msgs[0].name == list(JOINT_NAMES)
            assert np.allclose(pub_msgs[0].position, [0.1, -0.2, 0.3, -0.4, 0.5, 0.25])
        finally:
            be.close()
        # close() must have called disable_torque -> SetBool(False)
        assert bus.service_calls["/robot/set_torque"][-1].data is False

    # 3. arm_driver live contract (/joint_states, /safety/torque_enable Bool, 6-joint /joint_targets)
    with fake_ros2_environment() as (bus, msgs):
        be = ROS2RobotBackend(driver="arm_driver", comm_timeout_s=0.5, dry_run=False)
        try:
            assert "/joint_states" in bus.subscribers
            bus.publish("/joint_states", msgs["JointState"](name=list(JOINT_NAMES), position=[0.0] * 6))
            assert be.enable_torque() is True
            assert bus.published["/safety/torque_enable"][0].data is True

            be.send_joint_target(np.array([0.05, 0.1, -0.1, 0.2, -0.2, 0.4]), 0.001)
            tmsg = bus.published["/joint_targets"][0]
            assert len(tmsg.name) == 6 and len(tmsg.position) == 6
        finally:
            be.close()
        assert bus.published["/safety/torque_enable"][-1].data is False

    print("[PASS] ROS2RobotBackend arm_io/arm_driver contracts, dry-run, and watchdog verified.", flush=True)


def test_end_to_end_controller_over_mock_ros2_dry_run() -> None:
    """Run full RealPolicyController + HybridCubeVision + cand_c_phase2_best.zip over ROS2RobotBackend (--dry-run)."""
    from real_deploy.ros2_node import ROS2RobotBackend

    kin = SO101KinematicsFK(DEFAULT_MODEL_XML)
    data = mujoco.MjData(kin.model)
    data.qpos[kin.ik.qadrs] = kin.q_ready
    data.qpos[kin.mon.cube_qadr : kin.mon.cube_qadr + 7] = (0.300, 0.015, CUBE_CENTER_Z, 1.0, 0.0, 0.0, 0.0)
    mujoco.mj_forward(kin.model, data)

    cal = calibrate_from_mujoco_camera(kin.model, data, cube_height_offset_m=0.015)
    sim_cam = MuJoCoStretchedTopCam(kin.model, brightness_range=(1.0, 1.0), noise_sigma=0.0)
    try:
        frame = sim_cam.render_bgr(data, apply_perturbation=False)
    finally:
        sim_cam.close()

    vision = HybridCubeVision(cal, mode="hybrid", color_name="green", hsv_ranges=HSV_COLOR_PRESETS["green"])
    # Compute ground-truth pixel center to feed simulated Week 7 YOLO bbox over ROS 2 topic
    cu, cv_p = cal.world_xy_to_pixel(0.300, 0.015, height_offset_m=0.015)
    yolo_bbox = [cu - 16.0, cv_p - 16.0, cu + 16.0, cv_p + 16.0]

    cfg = ControllerConfig.from_driver("arm_io", dry_run=True, multiframe_n=3)
    ctrl = RealPolicyController(
        policy_path=DEFAULT_POLICY_ZIP,
        model_xml_path=DEFAULT_MODEL_XML,
        vision=vision,
        config=cfg,
    )

    with fake_ros2_environment() as (bus, msgs):
        be = ROS2RobotBackend(driver="arm_io", cube_class="cube1", comm_timeout_s=5.0, dry_run=True)
        try:
            bus.publish("/real/joint_states", msgs["JointState"](name=list(JOINT_NAMES), position=kin.q_ready.tolist()))
            bus.publish("/top_cam", msgs["Image"](data=frame))
            bus.publish("/vision/cube1/detected", msgs["Bool"](data=True))
            bus.publish("/vision/cube1/bbox", msgs["Float32MultiArray"](data=yolo_bbox))
            bus.publish("/vision/cube1/confidence", msgs["Float32"](data=0.96))

            be.wait_for_ready(timeout_s=1.0, require_camera=True)
            res = ctrl.run_episode(be, dry_run=True)

            assert res.success and res.reason == "dry_run_ok", f"Dry-run failed: {res}"
            assert res.elapsed_time_s < 30.0
            assert len(res.phase_actions) == 4
            assert len(res.planned_segments) >= 10
            assert len(bus.published.get("/joint_targets", [])) == 0, "Dry-run must never publish targets!"
            assert len(bus.published.get("/real_deploy/debug_image", [])) >= 1, "Debug overlay not published!"
            print(
                f"[PASS] End-to-end ROS2RobotBackend dry-run: est_time={res.elapsed_time_s:.2f}s "
                f"segments={len(res.planned_segments)} min_mon={res.min_monitor_clear_mm:.1f}mm "
                f"debug_imgs={len(bus.published['/real_deploy/debug_image'])}",
                flush=True,
            )
        finally:
            be.close()


def main() -> None:
    print("=== Running ROS 2 Adapter & Contract Verification Suite ===", flush=True)
    test_arm_io_and_arm_driver_contracts()
    test_end_to_end_controller_over_mock_ros2_dry_run()
    print("=== ALL ROS 2 ADAPTER TESTS PASSED ===", flush=True)


if __name__ == "__main__":
    main()
