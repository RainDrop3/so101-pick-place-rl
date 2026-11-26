"""Scenario tests for the Advanced success judgment (SIMULATION_PLAN v2.1 §2-2, M1·M2).

Run from test2/:  python -m tests.test_success_judgment [-k name] [-v]
(pytest is not installed in the shared venv; this file has its own tiny runner.)
"""
from __future__ import annotations

import sys
import time
import traceback

import numpy as np

from pick_place.env import PickPlaceEnv
from pick_place.scripted import (GRIP_CLOSE, GRIP_OPEN, PickPlaceParams, Trace, follow_waypoints, idle,
                                 run_pick_place)

ENV = PickPlaceEnv()
VERBOSE = "-v" in sys.argv


def log(*a):
    if VERBOSE:
        print("     ", *a)


def any_success(tr: Trace) -> bool:
    return any(i["is_success"] for i in tr.infos)


def assert_physically_inside(env, what: str) -> None:
    assert env.bottom_xy_inside() and env.resting_on_floor(), (
        f"{what}: setup failed — cube not resting inside target (cube {np.round(env.cube_position(), 4)})")


def push_until(env, tr: Trace, axis: int, direction: float, goal: float, start_offset: float,
               grip: float = GRIP_CLOSE, z_low: float = 0.016, z_high: float = 0.060,
               step_m: float = 0.003, max_iter: int = 60) -> None:
    """Push the cube along base axis `axis` (0=x, 1=y) until its center passes `goal`."""
    cube = env.cube_position()
    sz = env._surface_z
    start = cube.copy()
    start[axis] = cube[axis] + start_offset
    if axis == 1:
        start[0] = cube[0] + 0.005
    high, low = start.copy(), start.copy()
    high[2], low[2] = sz + z_high, sz + z_low
    up_here = env.tcp_target.copy()
    up_here[2] = sz + z_high
    follow_waypoints(env, [up_here, high, low], grip, tr)
    for _ in range(max_iter):
        if direction * (env.cube_position()[axis] - goal) >= 0:
            break
        w = env.tcp_target.copy()
        w[axis] += direction * step_m
        follow_waypoints(env, [w], grip, tr, timeout=6, tol_meas=0.006)
    back = env.tcp_target.copy()          # 경사진 턱면에 걸린 큐브를 끌고 가지 않도록 먼저 물러남
    back[axis] -= direction * 0.015
    follow_waypoints(env, [back], grip, tr, timeout=10)
    w = env.tcp_target.copy()
    w[2] = sz + z_high
    follow_waypoints(env, [w], grip, tr)
    idle(env, 10, grip=grip, tr=tr)
    log(f"push axis {axis} dir {direction:+.0f}: cube now {np.round(env.cube_position(), 4)}")


# --------------------------------------------------------------------------- tests
def test_constants():
    assert ENV.max_steps == 600, ENV.max_steps
    assert ENV.hold_required_steps == 41, ENV.hold_required_steps
    assert ENV.metadata["render_fps"] == 20
    assert abs(ENV.dt - 0.05) < 1e-12


def test_legit_pick_place_success_and_2s_boundary():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.03), "cube_yaw": np.radians(20)})
    tr = run_pick_place(ENV)
    last = tr.last()
    assert last["is_success"], f"legit run failed: {last['termination_reason']} phases {tr.phases[-1]}"
    assert last["termination_reason"] == "success"
    assert last["lift_reset_count"] == 0
    assert all(last["funnel"].values()), last["funnel"]
    # 2.0 s boundary: hold streak 1 -> 41, success exactly 40 steps (2.00 s) after first satisfied step
    hs = [i["hold_steps"] for i in tr.infos]
    k_succ = len(hs) - 1
    k_first = k_succ - 40
    assert hs[k_first] == 1 and hs[k_first - 1] == 0, hs[k_first - 2:k_first + 2]
    assert not tr.infos[k_succ - 1]["is_success"], "success one step early (1.95 s)"
    assert abs(last["hold_elapsed_s"] - 2.0) < 1e-9, last["hold_elapsed_s"]
    assert last["elapsed_steps"] <= 600
    log(f"success at step {last['elapsed_steps']} ({last['elapsed_time_s']:.2f} s), hold from step {k_first + 1}")


def test_2s_boundary_contact_at_1p95s_resets_hold():
    ENV.reset(seed=0, options={"cube_xy": (0.30, -0.03), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, hook=lambda e, info, ph: "stop" if info["hold_steps"] == 40 else None)
    assert tr.last()["hold_steps"] == 40 and not tr.last()["is_success"]
    real = ENV._contacts_now

    def touching():
        c = real()
        c["robot"] = True
        return c

    ENV._contacts_now = touching          # robot-cube contact during the 41st step (t = 1.95..2.00 s)
    try:
        _, _, term, _, info = ENV.step(np.array([0, 0, 0, GRIP_OPEN], dtype=np.float32))
    finally:
        del ENV._contacts_now
    assert not info["is_success"] and info["hold_steps"] == 0 and not term
    tr2 = idle(ENV, 60)
    k = next(j for j, i in enumerate(tr2.infos) if i["is_success"])
    assert k == 40, f"success {k + 1} steps after the reset (expected 41)"


def test_lift_then_place_outside_then_push_in_fails():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, PickPlaceParams(place_xy=(0.390, 0.058)),
                        hook=lambda e, info, ph: "stop" if ph == "done" else None)
    assert tr.last()["lift_reset_count"] >= 1 and not tr.last()["has_lifted"], "landing outside must reset lift"
    push_until(ENV, tr, axis=1, direction=-1, goal=0.0005, start_offset=0.040)
    idle(ENV, 60, tr=tr)
    assert_physically_inside(ENV, "push-in")
    assert not any_success(tr), "push-in after outside landing was counted as success"
    log(f"final cube {np.round(ENV.cube_position(), 4)} resets {tr.last()['lift_reset_count']}")


def test_drag_held_cube_into_target_fails():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, PickPlaceParams(place_xy=(0.390, 0.058), release=False),
                        hook=lambda e, info, ph: "stop" if ph == "hold_closed" else None)
    press = ENV.tcp_target - np.array([0, 0, 0.004])
    follow_waypoints(ENV, [press], GRIP_CLOSE, tr, timeout=10)
    assert ENV.is_cube_touching_floor(), "drag setup: cube not on the floor"
    assert tr.last()["lift_reset_count"] >= 1, "floor contact outside the target must reset lift"
    for _ in range(20):
        if ENV.cube_position()[1] <= 0.0005:
            break
        w = ENV.tcp_target - np.array([0, 0.004, 0])
        follow_waypoints(ENV, [w], GRIP_CLOSE, tr, timeout=6, tol_meas=0.006)
    w = ENV.tcp_target.copy()
    follow_waypoints(ENV, [w], GRIP_OPEN, tr, timeout=6)
    a = ENV.kin.approach_axis(ENV.data)
    follow_waypoints(ENV, [ENV.tcp_target - 0.06 * a], GRIP_OPEN, tr)
    idle(ENV, 60, tr=tr)
    assert_physically_inside(ENV, "drag")
    assert not any_success(tr), "dragging a held cube into the target was counted as success"


def test_launched_cube_without_grasp_does_not_latch_lift():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    ENV.data.qvel[ENV._object_dof_adr + 2] = 1.2       # collision-like kick (~7 cm flight)
    tr = idle(ENV, 40)
    last = tr.last()
    assert last["max_lift_m"] >= 0.025, last["max_lift_m"]
    assert not last["has_lifted"] and not last["funnel"]["lift"]


def test_dropped_into_target_without_grasp_fails():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    q = ENV._object_qpos_adr
    world = ENV._base_to_world(np.array([0.390, 0.0, 0.06]))
    ENV.data.qpos[q:q + 3] = world
    tr = idle(ENV, 80)
    assert_physically_inside(ENV, "drop")
    assert not any_success(tr) and not tr.last()["has_lifted"]


def test_single_jaw_launch_does_not_latch_lift():
    """Cube pressed against the fixed jaw only (moving jaw wide open) and kicked upward."""
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, hook=lambda e, info, ph: "stop" if ph == "close" else None)
    c_axis = ENV.kin.closing_axis(ENV.data)
    press = ENV.tcp_target + 0.009 * c_axis          # fixed-jaw inner face moves toward the cube (+c)
    follow_waypoints(ENV, [press], GRIP_OPEN, tr, timeout=8, tol_meas=0.003)
    c = ENV._contacts_now()
    assert c["fixed"] and not c["moving"], f"setup: contacts {c}"
    ENV.data.qvel[ENV._object_dof_adr + 2] = 1.5
    for _ in range(30):
        _, _, _, _, info = ENV.step(np.array([0, 0, 0, GRIP_OPEN], dtype=np.float32))
        tr.infos.append(info)
    log(f"max lift {tr.last()['max_lift_m'] * 1e3:.1f} mm")
    assert tr.last()["max_lift_m"] >= 0.025, f"setup: launch too low {tr.last()['max_lift_m']:.3f}"
    assert not any(i["has_lifted"] for i in tr.infos), "single-jaw contact latched a lift"


def test_holding_closed_on_target_fails():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, PickPlaceParams(release=False), max_steps=400)
    assert tr.phases[-1] == "hold_closed"
    assert ENV.bottom_xy_inside() and ENV.is_cube_touching_robot()
    assert not any_success(tr)


def test_open_without_retreat_fails_on_separation():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, PickPlaceParams(retreat_dist=0.0), max_steps=300)
    last = tr.last()
    d = float(np.linalg.norm(last["eef_position"] - last["cube_position"]))
    assert not last["cube_touching_robot"] and last["gripper_qpos"] >= 0.35
    assert d < 0.035, f"setup: EEF already {d * 1e3:.1f} mm away"
    assert ENV.bottom_xy_inside() and ENV.resting_on_floor()
    assert not any_success(tr), "hovering open gripper (<35 mm) was counted as released"
    log(f"eef-cube {d * 1e3:.1f} mm, no contact, gripper {last['gripper_qpos']:.2f}")


def test_release_from_10mm_counts_and_keeps_lift():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, PickPlaceParams(place_clearance=0.010))
    last = tr.last()
    assert last["lift_reset_count"] == 0, "landing inside the target must not reset lift (N1 regression)"
    assert last["is_success"], last["termination_reason"]


def test_inside_landing_pushed_out_and_back_fails():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, hook=lambda e, info, ph: "stop" if ph == "done" else None)
    assert ENV.bottom_xy_inside()
    push_until(ENV, tr, axis=1, direction=+1, goal=0.045, start_offset=-0.018, grip=GRIP_OPEN)
    assert tr.last()["lift_reset_count"] >= 1, "pushed out of the target must reset lift"
    push_until(ENV, tr, axis=1, direction=-1, goal=0.0005, start_offset=0.040)
    idle(ENV, 60, tr=tr)
    assert_physically_inside(ENV, "out-and-back")
    assert not any_success(tr)


def test_success_after_30s_does_not_count():
    ENV.reset(seed=0, options={"cube_xy": (0.30, 0.0), "cube_yaw": 0.0})
    tr = run_pick_place(ENV, hook=lambda e, info, ph: "stop" if ph == "release" else None)
    while tr.last()["elapsed_steps"] < 575:
        idle(ENV, 1, grip=GRIP_CLOSE, tr=tr)
    rest = run_pick_place.__wrapped__ if hasattr(run_pick_place, "__wrapped__") else None  # noqa: F841
    a = ENV.kin.approach_axis(ENV.data)
    follow_waypoints(ENV, [ENV.tcp_target], GRIP_OPEN, tr, timeout=6)
    follow_waypoints(ENV, [ENV.tcp_target - 0.06 * a], GRIP_OPEN, tr)
    idle(ENV, 100, tr=tr)
    last = tr.last()
    assert last["elapsed_steps"] == 600 and last["termination_reason"] == "timeout", last["termination_reason"]
    assert not any_success(tr)
    assert last["hold_steps"] > 0, "setup: hold never started before the time limit"


def test_seed_to_spawn_is_independent_of_dr_rng():
    _, i1 = ENV.reset(seed=7)
    ENV._dr_rng.random(100)                 # DR draws must not shift spawns
    _, i2 = ENV.reset(seed=7)
    _, i3 = ENV.reset(seed=8)
    s1 = (i1["spawn_x"], i1["spawn_y"], i1["spawn_yaw"])
    s2 = (i2["spawn_x"], i2["spawn_y"], i2["spawn_yaw"])
    s3 = (i3["spawn_x"], i3["spawn_y"], i3["spawn_yaw"])
    assert s1 == s2 and s1 != s3
    assert 0.27 <= s1[0] <= 0.33 and -0.06 <= s1[1] <= 0.06


# --------------------------------------------------------------------------- runner
def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    if "-k" in sys.argv:
        key = sys.argv[sys.argv.index("-k") + 1]
        tests = [(n, f) for n, f in tests if key in n]
    failed = 0
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
            print(f"PASS {name} ({time.perf_counter() - t:.1f}s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc}", flush=True)
            if VERBOSE:
                traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
