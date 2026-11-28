#!/usr/bin/env python3
"""Preflight environment & ROS 2 Humble compatibility doctor for SO-101 real_deploy.

Run this on the 410-lab PC before touching the physical robot:
  python3 real_deploy/scripts/preflight_ros2_check.py [--driver arm_io|arm_driver] [--skip-live]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _status(ok: bool, label: str, detail: str) -> bool:
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {label}: {detail}", flush=True)
    return ok


def _warn(label: str, detail: str) -> None:
    print(f"[WARN] {label}: {detail}", flush=True)


def run_preflight(
    *,
    driver: str = "arm_io",
    model_path: str | Path = REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip",
    homography_path: str | Path = REPO_ROOT / "real_deploy" / "config" / "homography.yaml",
    require_ros2: bool = True,
    check_live: bool = False,
    live_timeout_s: float = 3.0,
) -> dict[str, Any]:
    results: dict[str, Any] = {"all_ok": True, "checks": {}}
    all_ok = True

    # 1. Python version check (ROS 2 Humble requires 3.10 on Ubuntu 22.04)
    py_ver = sys.version_info
    py_str = f"{py_ver.major}.{py_ver.minor}.{py_ver.micro} ({sys.executable})"
    if require_ros2:
        ok_py = (py_ver.major, py_ver.minor) == (3, 10)
        all_ok &= _status(ok_py, "Python 3.10 (ROS 2 Humble ABI)", py_str)
    else:
        ok_py = py_ver >= (3, 10)
        all_ok &= _status(ok_py, "Python >= 3.10 (offline mode)", py_str)
    results["checks"]["python"] = {"ok": ok_py, "detail": py_str}

    # Check conda shadowing warning
    if "conda" in sys.executable or "miniforge" in sys.executable:
        _warn("Conda/Miniforge active", "ROS 2 Humble 실행 전 'conda deactivate' 및 /usr/bin/python3.10 venv 사용 권장")

    # 2. NumPy < 2.0 ABI check (required by ros-humble-cv-bridge)
    try:
        import numpy as np
        np_major = int(np.__version__.split(".")[0])
        ok_np = np_major < 2
        all_ok &= _status(ok_np, "NumPy < 2.0 (cv_bridge ABI)", f"numpy=={np.__version__}")
        results["checks"]["numpy"] = {"ok": ok_np, "version": np.__version__}
    except Exception as exc:
        all_ok &= _status(False, "NumPy import", str(exc))
        results["checks"]["numpy"] = {"ok": False, "error": str(exc)}

    # 3. Core RL + MuJoCo + OpenCV stack
    rl_versions: dict[str, str] = {}
    ok_rl = True
    for mod_name in ("torch", "stable_baselines3", "gymnasium", "mujoco", "cv2", "yaml"):
        try:
            m = __import__(mod_name)
            rl_versions[mod_name] = getattr(m, "__version__", "OK")
        except Exception as exc:
            ok_rl = False
            rl_versions[mod_name] = f"MISSING ({exc})"
    all_ok &= _status(ok_rl, "RL/MuJoCo/CV stack", ", ".join(f"{k}={v}" for k, v in rl_versions.items()))
    results["checks"]["rl_stack"] = {"ok": ok_rl, "versions": rl_versions}

    # 4. ROS 2 Humble imports (rclpy, cv_bridge, sensor_msgs, std_msgs, std_srvs)
    ros_ok = True
    ros_missing: list[str] = []
    for mod_name in ("rclpy", "cv_bridge", "sensor_msgs.msg", "std_msgs.msg", "std_srvs.srv"):
        try:
            __import__(mod_name)
        except Exception as exc:
            ros_ok = False
            ros_missing.append(f"{mod_name}: {exc}")
    if require_ros2:
        all_ok &= _status(ros_ok, "ROS 2 Humble imports", "all OK" if ros_ok else "; ".join(ros_missing))
    else:
        if ros_ok:
            _status(True, "ROS 2 Humble imports (optional)", "all OK")
        else:
            _warn("ROS 2 Humble imports (skipped)", "not installed in this env (--allow-no-ros2)")
    results["checks"]["ros2_imports"] = {"ok": ros_ok, "missing": ros_missing}

    # 5. DDS environment variables check
    domain_id = os.environ.get("ROS_DOMAIN_ID", "")
    localhost_only = os.environ.get("ROS_LOCALHOST_ONLY", "")
    rmw_impl = os.environ.get("RMW_IMPLEMENTATION", "")
    dds_detail = (
        f"ROS_DOMAIN_ID={domain_id or '<unset>'}, "
        f"ROS_LOCALHOST_ONLY={localhost_only or '<unset>'}, "
        f"RMW_IMPLEMENTATION={rmw_impl or '<unset>'}"
    )
    if domain_id and localhost_only == "0" and rmw_impl == "rmw_fastrtps_cpp":
        _status(True, "DDS Env Vars", dds_detail)
    else:
        _warn("DDS Env Vars", f"{dds_detail} (410호 현장에서는 양쪽 동일 ROS_DOMAIN_ID, ROS_LOCALHOST_ONLY=0, RMW_IMPLEMENTATION=rmw_fastrtps_cpp 필수)")
    results["checks"]["dds_env"] = {"detail": dds_detail}

    # 6. Policy model loading & 24D actor isolation test
    if ok_rl:
        try:
            from phase2.final_policy import load_policy_cpu, verify_actor_isolation, predict_actor_only
            import numpy as np

            t0 = time.perf_counter()
            policy = load_policy_cpu(model_path)
            rep = verify_actor_isolation(policy, n_checks=8)
            a_test = predict_actor_only(policy, np.zeros(24, dtype=np.float32))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok_pol = (
                rep["max_critic_sensitivity"] == 0.0
                and rep["actor_input_dim"] == 24
                and rep["actor_layernorms"] == 2
                and a_test.shape == (6,)
                and bool(np.all(np.isfinite(a_test)))
            )
            all_ok &= _status(
                ok_pol,
                "Policy CPU load & 24D isolation",
                f"loaded in {dt_ms:.0f}ms, critic_sens={rep['max_critic_sensitivity']:.1e}, a0={np.round(a_test, 4).tolist()}",
            )
            results["checks"]["policy"] = {"ok": ok_pol, "report": rep}
        except Exception as exc:
            all_ok &= _status(False, "Policy CPU load & 24D isolation", str(exc))
            results["checks"]["policy"] = {"ok": False, "error": str(exc)}

    # 7. Homography YAML check
    try:
        from real_deploy.homography_calib import HomographyCalibrator

        cal = HomographyCalibrator.load_yaml(homography_path)
        m = cal.metrics
        src = cal.metadata.get("source", "unknown")
        ok_hom = cal.H_px_to_m.shape == (3, 3) and (m is None or m.passed)
        detail = f"source={src}, image_size={cal.image_size}"
        if m is not None:
            detail += f", rmse={m.rmse_mm:.3f}mm, max={m.max_mm:.3f}mm"
        all_ok &= _status(ok_hom, "Homography YAML", detail)
        if src == "mujoco_top_view":
            _warn("Homography Source", "현재 시뮬 기본 호모그래피입니다. 410호 현장에서는 반드시 --ros-snapshot으로 재캘리브레이션하세요.")
        results["checks"]["homography"] = {"ok": ok_hom, "detail": detail}
    except Exception as exc:
        all_ok &= _status(False, "Homography YAML", str(exc))
        results["checks"]["homography"] = {"ok": False, "error": str(exc)}

    # 8. Optional live ROS 2 topic probe
    if check_live and ros_ok:
        try:
            from real_deploy.ros2_node import ROS2RobotBackend

            be = ROS2RobotBackend(driver=driver, dry_run=True)
            try:
                be.wait_for_ready(timeout_s=live_timeout_s, require_camera=True)
                q = be.get_joint_positions()
                frm = be.get_camera_frame()
                shape = None if frm is None else frm.shape
                ok_live = q.shape == (6,) and frm is not None
                all_ok &= _status(ok_live, f"Live ROS 2 ({driver})", f"q={np.round(q, 3).tolist()}, top_cam={shape}")
                results["checks"]["live_ros2"] = {"ok": ok_live}
            finally:
                be.close()
        except Exception as exc:
            all_ok &= _status(False, f"Live ROS 2 ({driver})", str(exc))
            results["checks"]["live_ros2"] = {"ok": False, "error": str(exc)}

    results["all_ok"] = bool(all_ok)
    print(f"\n=== Preflight Summary: {'ALL CHECKS PASSED' if all_ok else 'ISSUES FOUND'} ===", flush=True)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="SO-101 ROS 2 Humble + Python 3.10 Preflight Checker")
    p.add_argument("--driver", choices=("arm_io", "arm_driver"), default="arm_io")
    p.add_argument("--model", type=str, default=str(REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip"))
    p.add_argument("--homography", type=str, default=str(REPO_ROOT / "real_deploy" / "config" / "homography.yaml"))
    p.add_argument("--skip-live", action="store_true", help="Skip live topic reception check")
    p.add_argument("--allow-no-ros2", action="store_true", help="Do not fail if rclpy is absent (offline PC check)")
    p.add_argument("--timeout-s", type=float, default=3.0)
    args = p.parse_args(argv)

    res = run_preflight(
        driver=args.driver,
        model_path=args.model,
        homography_path=args.homography,
        require_ros2=not args.allow_no_ros2,
        check_live=not args.skip_live,
        live_timeout_s=args.timeout_s,
    )
    return 0 if res["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
