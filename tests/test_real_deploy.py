"""Automated verification suite for real_deploy (Phase 1 real-world ROS 2 pipeline).

Verifies all 4 required acceptance gates from docs/real_ros2_deploy_prompt.md:
  1. 24D observation 1:1 parity vs PickPlaceSkill6DEnv._build_actor_obs() (< 1e-6)
  2. 16:9->4:3 stretched homography + MORPH_OPEN + minAreaRect accuracy (< 2.0 mm, < 2.0 deg)
  3. Full PC closed-loop simulation loopback (Seed 100..129, 30 episodes) with
     stretched 640x480 EGL vision (+-20% lighting, sigma=8 noise) + multiframe median
     + velocity-limited min-jerk (BOTH arm_driver & arm_io speed profiles) + predict_actor_only()
     -> success >= 96.7%, abnormal collisions == 0, elapsed < 30.0 s
  4. Autonomous empty-grip detection & re-grasp recovery integration test:
     push cube 15 mm before Step 1 -> miss -> detect empty grip -> return to ready
     -> re-observe -> SAC re-infer -> 2.0s hold success within 30.0 s.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import mujoco
import numpy as np

from phase1.kinematics_6d import CUBE_CENTER_Z, SPAWN_X, SPAWN_Y, SURFACE_Z, yaw_mod_90
from phase1.skill_env import PickPlaceSkill6DEnv
from phase2.final_policy import load_policy_cpu, predict_actor_only
from real_deploy.homography_calib import (
    DEFAULT_CHECKER_POINTS_WORLD_M,
    HSV_COLOR_PRESETS,
    HomographyCalibrator,
    calibrate_from_mujoco_camera,
    calibrate_hsv_from_samples,
)
from real_deploy.hybrid_vision import (
    HybridCubeVision,
    MuJoCoStretchedTopCam,
    MultiFramePoseFilter,
    VisionDetection,
)
from real_deploy.policy_controller import (
    DEFAULT_MODEL_XML,
    DEFAULT_POLICY_ZIP,
    ControllerConfig,
    MuJoCoLoopbackBackend,
    RealPolicyController,
    SO101KinematicsFK,
    build_actor_obs_24d,
    compute_velocity_limited_duration,
)

DEV_SEEDS = list(range(100, 130))  # Strictly dev seeds 100..129 (never touch sealed 0..9)


def test_1_obs_24d_exact_parity() -> dict:
    """Criterion 1: real_deploy 24D obs builder == PickPlaceSkill6DEnv._build_actor_obs() (< 1e-6)."""
    env = PickPlaceSkill6DEnv(asymmetric=True)
    kin = SO101KinematicsFK(DEFAULT_MODEL_XML)
    policy = load_policy_cpu(DEFAULT_POLICY_ZIP)

    max_obs_diff = 0.0
    max_act_diff = 0.0
    checks = 0

    for seed in [100, 105, 112, 120, 129]:
        obs_dict, _ = env.reset(seed=seed)
        for _step in range(4):
            # Synchronize MuJoCo FK site_xpos with current post-integration qpos before parity check
            mujoco.mj_kinematics(env.model, env.data)
            env_actor_obs = env._build_actor_obs()
            q_meas = env.data.qpos[env.ik.qadrs] - env._joint_zero_bias
            tcp_fk = kin.fk_tcp(q_meas)
            built_obs = build_actor_obs_24d(
                q_meas=q_meas,
                ik_ranges=kin.ik.ranges,
                tcp_xyz=tcp_fk,
                latched_xy=env._latched_xy,
                latched_yaw=env._latched_yaw,
                q_cmd_grip=float(env._q_cmd[5]),
                is_latched=bool(env._is_latched),
                phase=int(env._phase),
                elapsed_time_s=float(env.data.time),
                surface_z_m=SURFACE_Z,
            )
            diff = float(np.max(np.abs(env_actor_obs - built_obs)))
            max_obs_diff = max(max_obs_diff, diff)

            act_env = predict_actor_only(policy, env_actor_obs)
            act_built = predict_actor_only(policy, built_obs)
            max_act_diff = max(max_act_diff, float(np.max(np.abs(act_env - act_built))))
            checks += 1

            obs_dict, _, terminated, truncated, _ = env.step(act_env)
            if terminated or truncated:
                break

    assert max_obs_diff < 1e-6, f"24D obs mismatch: {max_obs_diff}"
    assert max_act_diff < 1e-6, f"Action mismatch from built 24D obs: {max_act_diff}"
    result = {"checks": checks, "max_obs_diff": max_obs_diff, "max_act_diff": max_act_diff}
    print(f"[PASS Test 1] 24D Obs Parity: {result}", flush=True)
    return result


def test_2_stretched_homography_and_vision_accuracy() -> dict:
    """Criterion 2: 16:9->640x480 stretched homography + MORPH_OPEN + minAreaRect (< 2.0 mm, < 2.0 deg)."""
    model = mujoco.MjModel.from_xml_path(str(DEFAULT_MODEL_XML))
    data = mujoco.MjData(model)
    kin = SO101KinematicsFK(DEFAULT_MODEL_XML)
    mujoco.mj_forward(model, data)

    cal = calibrate_from_mujoco_camera(model, data, capture_wh=(1280, 720), output_wh=(640, 480), cube_height_offset_m=0.015)
    assert cal.metrics is not None and cal.metrics.passed, f"Homography calibration failed: {cal.metrics}"
    assert cal.metrics.rmse_mm < 2.0 and cal.metrics.max_mm < 2.0

    # Save & reload YAML round-trip check
    tmp_yaml = REPO_ROOT / "real_deploy" / "config" / "homography.yaml"
    cal.save_yaml(tmp_yaml)
    cal_reloaded = HomographyCalibrator.load_yaml(tmp_yaml)
    assert np.allclose(cal.H_px_to_m, cal_reloaded.H_px_to_m, atol=1e-10)

    # Test box_points_to_world_xy_yaw API directly on a 45-deg world square projected to stretched 640x480
    theta_true = np.radians(37.0)
    c, s = np.cos(theta_true), np.sin(theta_true)
    rot = np.array([[c, -s], [s, c]])
    local4 = np.array([[-0.0125, -0.0125], [0.0125, -0.0125], [0.0125, 0.0125], [-0.0125, 0.0125]])
    world4 = np.array([0.310, -0.040]) + local4 @ rot.T
    px4 = cal.world_points_to_pixel(world4, height_offset_m=0.015)
    bx, by, byaw = cal.box_points_to_world_xy_yaw(px4, height_offset_m=0.015)
    assert np.hypot(bx - 0.310, by + 0.040) * 1000.0 < 0.1
    assert abs(np.degrees(yaw_mod_90(byaw - theta_true))) < 0.1

    # Test HSV eyedropper calibration (including red hue wrap-around)
    red_bgr = np.array([[20, 25, 220], [18, 30, 235], [25, 20, 210]], dtype=np.uint8)
    red_bands = calibrate_hsv_from_samples(red_bgr)
    assert len(red_bands) >= 1

    # Evaluate stretched 16:9->4:3 EGL top_view across all 30 dev seeds (Seed 100..129)
    sim_cam = MuJoCoStretchedTopCam(
        model, capture_wh=(1280, 720), output_wh=(640, 480), brightness_range=(1.0, 1.0), noise_sigma=0.0
    )
    vision_hsv = HybridCubeVision(cal_reloaded, mode="hsv_only", color_name="green", sim_cam=sim_cam)
    vision_hyb = HybridCubeVision(cal_reloaded, mode="hybrid", color_name="green", sim_cam=sim_cam)

    xy_errs_mm: list[float] = []
    yaw_errs_deg: list[float] = []
    hybrid_xy_errs_mm: list[float] = []

    try:
        for seed in DEV_SEEDS:
            rng = np.random.default_rng(seed)
            sx = float(rng.uniform(*SPAWN_X))
            sy = float(rng.uniform(*SPAWN_Y))
            syaw = float(rng.uniform(-np.pi, np.pi))

            mujoco.mj_resetData(model, data)
            data.qpos[kin.ik.qadrs] = kin.q_ready
            hy = 0.5 * syaw
            data.qpos[kin.mon.cube_qadr : kin.mon.cube_qadr + 7] = (
                sx, sy, CUBE_CENTER_Z, np.cos(hy), 0.0, 0.0, np.sin(hy)
            )
            mujoco.mj_forward(model, data)

            frame = sim_cam.render_bgr(data, apply_perturbation=False)
            det = vision_hsv.detect(frame)
            assert det.detected, f"Seed {seed}: cube not detected"
            xy_err = float(np.hypot(det.x_m - sx, det.y_m - sy) * 1000.0)
            yaw_err = abs(float(np.degrees(yaw_mod_90(det.yaw_mod_90_rad - syaw))))
            xy_errs_mm.append(xy_err)
            yaw_errs_deg.append(yaw_err)

            # Also verify hybrid mode with simulated YOLO AABB around cube pixel center
            cu, cv_p = det.center_uv
            sim_bbox = [cu - 16.0, cv_p - 16.0, cu + 16.0, cv_p + 16.0]
            det_h = vision_hyb.detect(frame, yolo_bbox=sim_bbox, yolo_detected=True, yolo_conf=0.95)
            assert det_h.detected and det_h.mode_used == "hybrid"
            hybrid_xy_errs_mm.append(float(np.hypot(det_h.x_m - sx, det_h.y_m - sy) * 1000.0))

        # Test MultiFramePoseFilter 4-fold circular median around +-45 deg boundary
        flt = MultiFramePoseFilter(window_size=5)
        for ang_deg in [44.0, 44.5, -44.8, 44.2, -44.9]:
            flt.push(VisionDetection(detected=True, x_m=0.30, y_m=0.0, yaw_mod_90_rad=np.radians(ang_deg), contour_area_px=260.0))
        med = flt.aggregate()
        assert abs(abs(np.degrees(med.yaw_mod_90_rad)) - 44.5) < 1.5, f"Circular median failed: {np.degrees(med.yaw_mod_90_rad)}"

        # Test Probe 0-C Latching rule (d_xy >= 90 mm & area >= 200 px)
        vision_hsv.reset_latch()
        d_good = VisionDetection(detected=True, x_m=0.300, y_m=0.010, yaw_mod_90_rad=0.2, contour_area_px=260.0)
        xy0, yaw0, latched0 = vision_hsv.update_latch(d_good, np.array([0.23, 0.0]), force=True)
        assert not latched0 and np.allclose(xy0, [0.300, 0.010])
        # Close approach (d_xy = 40 mm < 90 mm) -> must latch!
        d_occ = VisionDetection(detected=True, x_m=0.320, y_m=0.030, yaw_mod_90_rad=-0.4, contour_area_px=150.0)
        xy1, yaw1, latched1 = vision_hsv.update_latch(d_occ, np.array([0.300, 0.050]), force=False)
        assert latched1 and np.allclose(xy1, [0.300, 0.010]) and abs(yaw1 - 0.2) < 1e-9
    finally:
        sim_cam.close()

    mean_xy = float(np.mean(xy_errs_mm))
    max_xy = float(np.max(xy_errs_mm))
    mean_yaw = float(np.mean(yaw_errs_deg))
    max_yaw = float(np.max(yaw_errs_deg))
    assert mean_xy < 2.0, f"Mean XY error {mean_xy:.3f} mm >= 2.0 mm"
    assert mean_yaw < 2.0, f"Mean |yaw| error {mean_yaw:.3f} deg >= 2.0 deg"

    result = {
        "homography_rmse_mm": round(cal.metrics.rmse_mm, 4),
        "mean_xy_err_mm": round(mean_xy, 3),
        "max_xy_err_mm": round(max_xy, 3),
        "mean_abs_yaw_err_deg": round(mean_yaw, 3),
        "max_abs_yaw_err_deg": round(max_yaw, 3),
        "hybrid_mean_xy_err_mm": round(float(np.mean(hybrid_xy_errs_mm)), 3),
    }
    print(f"[PASS Test 2] Stretched 16:9->4:3 Homography & Vision (30 seeds): {result}", flush=True)
    return result


def _run_loopback_suite(driver: str) -> dict:
    ctrl_cfg = ControllerConfig.from_driver(
        driver,
        vel_safety_factor=0.85,
        multiframe_n=5,
        empty_grip_use_encoder=True,
        empty_grip_tol_rad=0.00004,
        empty_grip_use_vision=True,
        max_retries=2,
        max_retry_elapsed_s=20.0,
    )
    backend = MuJoCoLoopbackBackend(
        model_xml_path=DEFAULT_MODEL_XML,
        driver=driver,
        max_vel_rad_s=ctrl_cfg.max_vel_rad_s,
        control_hz=ctrl_cfg.control_hz,
        latency_ms=50.0,
        brightness_range=(0.80, 1.20),
        noise_sigma=8.0,
        cube_height_offset_m=0.015,
    )
    vision = HybridCubeVision(
        homography=backend.homography,
        mode="sim_mock",
        color_name="green",
        hsv_ranges=HSV_COLOR_PRESETS["green"],
        multiframe_n=ctrl_cfg.multiframe_n,
        sim_cam=backend.sim_cam,
    )
    controller = RealPolicyController(
        policy_path=DEFAULT_POLICY_ZIP,
        model_xml_path=DEFAULT_MODEL_XML,
        vision=vision,
        config=ctrl_cfg,
    )

    successes = 0
    collisions = 0
    monitor_hits = 0
    margins: list[float] = []
    yaws: list[float] = []
    times: list[float] = []
    min_mon_clear = 999.0
    failed_seeds: list[tuple[int, str]] = []

    try:
        # Also verify --dry-run on Seed 100
        backend.reset(seed=100)
        dry_res = controller.run_episode(backend, dry_run=True)
        assert dry_res.success and dry_res.reason == "dry_run_ok" and dry_res.elapsed_time_s < 30.0

        for seed in DEV_SEEDS:
            backend.reset(seed=seed)
            res = controller.run_episode(backend, dry_run=False)
            sm = res.sim_metrics
            if res.success:
                successes += 1
            else:
                failed_seeds.append((seed, res.reason))
            if sm.get("abnormal_collision", False):
                collisions += 1
            if sm.get("monitor_hit", False):
                monitor_hits += 1
            margins.append(float(sm.get("margin_mm", -99.0)))
            yaws.append(float(sm.get("final_abs_ym90_deg", 45.0)))
            times.append(float(res.elapsed_time_s))
            min_mon_clear = min(min_mon_clear, float(sm.get("min_monitor_clear_mm", 999.0)))
    finally:
        backend.close()

    sr = successes / len(DEV_SEEDS) * 100.0
    max_t = float(np.max(times))
    summary = {
        "driver": driver,
        "success_count": f"{successes}/{len(DEV_SEEDS)}",
        "success_rate_pct": round(sr, 2),
        "collisions": collisions,
        "monitor_hits": monitor_hits,
        "min_monitor_clear_mm": round(min_mon_clear, 2),
        "mean_margin_mm": round(float(np.mean(margins)), 2),
        "min_margin_mm": round(float(np.min(margins)), 2),
        "mean_abs_yaw_deg": round(float(np.mean(yaws)), 2),
        "mean_time_s": round(float(np.mean(times)), 2),
        "max_time_s": round(max_t, 2),
        "failed_seeds": failed_seeds,
    }
    assert sr >= 96.7, f"[{driver}] Success rate {sr:.1f}% < 96.7%: {summary}"
    assert collisions == 0 and monitor_hits == 0, f"[{driver}] Collision detected: {summary}"
    assert max_t < 30.0, f"[{driver}] Max time {max_t:.2f}s >= 30.0s: {summary}"
    print(f"[PASS Test 3 - {driver}] {summary}", flush=True)
    return summary


def test_3_pc_closed_loop_both_drivers() -> dict:
    """Criterion 3: 30-seed PC loopback for BOTH arm_driver and arm_io velocity profiles."""
    res_drv = _run_loopback_suite("arm_driver")
    res_io = _run_loopback_suite("arm_io")
    return {"arm_driver": res_drv, "arm_io": res_io}


def test_4_empty_grip_autonomous_recovery() -> dict:
    """Criterion 4: Push cube 15 mm before Step 1 -> empty grip detected -> ready -> re-observe -> SAC -> success < 30s."""
    ctrl_cfg = ControllerConfig.from_driver(
        "arm_driver",
        vel_safety_factor=0.85,
        multiframe_n=5,
        empty_grip_use_encoder=True,
        empty_grip_tol_rad=0.00004,
        empty_grip_use_vision=True,
        max_retries=2,
        max_retry_elapsed_s=20.0,
    )
    backend = MuJoCoLoopbackBackend(
        model_xml_path=DEFAULT_MODEL_XML,
        driver="arm_driver",
        max_vel_rad_s=ctrl_cfg.max_vel_rad_s,
        control_hz=ctrl_cfg.control_hz,
        latency_ms=50.0,
        brightness_range=(0.85, 1.15),
        noise_sigma=6.0,
        cube_height_offset_m=0.015,
    )
    vision = HybridCubeVision(
        homography=backend.homography,
        mode="sim_mock",
        color_name="green",
        hsv_ranges=HSV_COLOR_PRESETS["green"],
        multiframe_n=ctrl_cfg.multiframe_n,
        sim_cam=backend.sim_cam,
    )
    controller = RealPolicyController(
        policy_path=DEFAULT_POLICY_ZIP,
        model_xml_path=DEFAULT_MODEL_XML,
        vision=vision,
        config=ctrl_cfg,
        logger=lambda m: print(f"  [Test4] {m}", flush=True),
    )

    test_cases = [
        (100, (0.0, -0.015)),  # 15 mm push along -Y right before Step 1 close
        (101, (0.0, -0.015)),  # 15 mm push along -Y on rotated cube
        (102, (0.0, -0.015)),  # 15 mm push along -Y on another dev seed
    ]
    outcomes = []

    try:
        for seed, (dx, dy) in test_cases:
            backend.reset(seed=seed)
            perturbed = {"done": False}

            def _push_before_step1(phase: int, attempt: int) -> None:
                if phase == 0 and attempt == 0 and not perturbed["done"]:
                    # Shift cube 15 mm perpendicular to jaw opening right before Step 1 close
                    backend.perturb_cube_xy(dx, dy)
                    perturbed["done"] = True

            res = controller.run_episode(backend, dry_run=False, phase_hook=_push_before_step1)
            sm = res.sim_metrics
            assert perturbed["done"], f"Seed {seed}: perturbation hook did not fire"
            assert res.retries >= 1, f"Seed {seed}: expected empty-grip retry >= 1, got {res.retries}"
            assert len(res.empty_grip_events) >= 1, f"Seed {seed}: no empty_grip_events logged"
            assert res.success, f"Seed {seed}: recovery failed: reason={res.reason}, sim={sm}"
            assert res.elapsed_time_s < 30.0, f"Seed {seed}: elapsed {res.elapsed_time_s:.2f}s >= 30s"
            assert not sm.get("abnormal_collision", False), f"Seed {seed}: abnormal collision during recovery"
            outcomes.append({
                "seed": seed,
                "push_mm": [dx * 1000.0, dy * 1000.0],
                "retries": res.retries,
                "empty_grip_event": res.empty_grip_events[0],
                "elapsed_time_s": round(res.elapsed_time_s, 2),
                "margin_mm": sm["margin_mm"],
                "max_hold_time_s": sm["max_hold_time_s"],
                "success": res.success,
            })
    finally:
        backend.close()

    print(f"[PASS Test 4] Empty-Grip Autonomous Recovery (15 mm push, {len(outcomes)}/3 passed):", flush=True)
    for o in outcomes:
        print(f"  seed={o['seed']} retries={o['retries']} elapsed={o['elapsed_time_s']}s margin={o['margin_mm']}mm hold={o['max_hold_time_s']}s", flush=True)
    return {"cases": outcomes}


def main() -> None:
    print("=== Running real_deploy Full Acceptance Test Suite ===", flush=True)
    test_1_obs_24d_exact_parity()
    test_2_stretched_homography_and_vision_accuracy()
    test_3_pc_closed_loop_both_drivers()
    test_4_empty_grip_autonomous_recovery()
    print("=== ALL 4 ACCEPTANCE GATES PASSED ===", flush=True)


if __name__ == "__main__":
    main()
