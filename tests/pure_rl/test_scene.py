"""SceneMonitor / MonitorClearance tests (real MuJoCo model, fast)."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pure_rl.kinematics import CUBE_CENTER_Z, JOINT_NAMES, TARGET_XY
from pure_rl.scene import MonitorClearance, SceneMonitor


@pytest.fixture(scope="module")
def mon(mj_model):
    return SceneMonitor(mj_model)


def _place_cube(mon, model, yaw=0.0, xy=None):
    d = mujoco.MjData(model)
    mujoco.mj_resetData(model, d)
    xy = TARGET_XY if xy is None else xy
    a = mon.cube_qadr
    d.qpos[a : a + 3] = [xy[0], xy[1], CUBE_CENTER_Z]
    d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, d)
    return d


def test_loads_and_default_contacts(mon, mj_model):
    d = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, d)
    for _ in range(100):
        mujoco.mj_step(mj_model, d)
    c = mon.contacts(d)
    assert set(c) == {"fixed", "moving", "robot_cube", "cube_floor", "robot_floor",
                      "robot_obstacle", "monitor_hit"}
    assert c["cube_floor"]
    assert not c["robot_cube"]


def test_margin_axis_aligned_and_45deg(mon, mj_model):
    d0 = _place_cube(mon, mj_model, yaw=0.0)
    assert mon.target_margin_mm(d0) == pytest.approx(12.5, abs=0.05)
    assert mon.bottom_xy_inside(d0)
    d45 = _place_cube(mon, mj_model, yaw=np.pi / 4)
    assert mon.target_margin_mm(d45) == pytest.approx(25.0 - 12.5 * np.sqrt(2), abs=0.05)
    assert mon.target_margin_mm(d45) == pytest.approx(7.3, abs=0.1)
    assert mon.bottom_xy_inside(d45)


def test_bottom_xy_outside(mon, mj_model):
    d = _place_cube(mon, mj_model, xy=TARGET_XY + np.array([0.02, 0.0]))
    assert mon.target_margin_mm(d) < 0.0
    assert not mon.bottom_xy_inside(d)


def test_bottom_above_surface_and_positions(mon, mj_model):
    d = _place_cube(mon, mj_model)
    assert mon.cube_bottom_above_surface(d) == pytest.approx(0.0005, abs=1e-6)
    assert np.allclose(mon.cube_pos(d), [TARGET_XY[0], TARGET_XY[1], CUBE_CENTER_Z], atol=1e-9)
    tcp = mon.tcp_pos(d)
    assert tcp.shape == (3,)
    tcp[:] = 0.0  # copy, must not alias MuJoCo memory
    assert not np.allclose(mon.tcp_pos(d), 0.0)


def test_resting_on_floor_accepts_contacts(mon, mj_model):
    d = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, d)
    for _ in range(100):
        mujoco.mj_step(mj_model, d)
    assert mon.resting_on_floor(d)
    c = mon.contacts(d)
    assert mon.resting_on_floor(d, c)
    assert not mon.resting_on_floor(d, dict(c, cube_floor=False))


def _set_q(mon, model, d, q6):
    for n, v in zip(JOINT_NAMES, q6):
        d.qpos[int(model.jnt_qposadr[int(model.joint(n).id)])] = v
    mujoco.mj_forward(model, d)


def test_monitor_clearance_matches_monitor(mon, mj_model, kin):
    q = kin.ready_pose()
    mc = MonitorClearance(mj_model, mon)
    v = mc(q)
    assert np.isfinite(v) and v > 0.0
    d = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, d)
    _set_q(mon, mj_model, d, q)
    assert v == pytest.approx(mon.min_monitor_clearance_mm(d), abs=1e-6)
    # default monitor argument
    assert MonitorClearance(mj_model)(q) == pytest.approx(v, abs=1e-6)


def test_monitor_clearance_decreases_toward_monitor(mon, mj_model, kin):
    mc = MonitorClearance(mj_model, mon)
    q_ready = kin.ready_pose()
    vals = []
    for x in (0.23, 0.30, 0.36):
        q = kin.solve(np.array([x, 0.0, 0.14]), np.radians(55.0), 0.0)
        if q is None:
            continue
        vals.append(mc(np.concatenate([q, [0.5]])))
    assert len(vals) >= 2
    assert vals[0] == pytest.approx(mc(q_ready), abs=1e-6)
    assert all(a > b for a, b in zip(vals, vals[1:]))
