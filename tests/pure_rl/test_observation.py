"""66D actor observation + vision latch (design spec §3.3 ① ②)."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from pure_rl import ACTOR_DIM
from pure_rl.kinematics import TARGET_XY, WS_HI, WS_LO, lin_norm
from pure_rl.observation import ACTOR_LAYOUT, ActorObsBuilder, VisionLatch
from pure_rl.shield import SafetyShield


@pytest.fixture()
def builder(kin, cfg):
    return ActorObsBuilder(kin, cfg["shield"]["max_vel"], dt=0.10, time_limit_s=30.0)


@pytest.fixture()
def latch(cfg):
    lt = VisionLatch(cfg["vision"])
    lt.reset([0.30, 0.02], 0.3)
    return lt


def test_layout_covers_66():
    covered = np.zeros(ACTOR_DIM, dtype=int)
    for sl in ACTOR_LAYOUT.values():
        covered[sl] += 1
    assert np.all(covered == 1)
    assert ACTOR_DIM == 66


def test_reset_values(kin, builder, latch):
    q = kin.ready_pose()
    obs = builder.reset(q, q, latch)
    assert obs.shape == (66,) and obs.dtype == np.float32
    L = ACTOR_LAYOUT
    tcp = kin.fk_tcp(q)
    np.testing.assert_allclose(obs[L["q_meas"]], lin_norm(q, kin.ranges[:, 0], kin.ranges[:, 1]), atol=1e-6)
    assert np.all(obs[L["dq_meas"]] == 0.0)
    np.testing.assert_allclose(obs[L["tcp_xyz"]], lin_norm(tcp, WS_LO, WS_HI), atol=1e-6)
    np.testing.assert_allclose(obs[L["pitch"]], lin_norm(np.radians(55.0), np.radians(30), np.radians(82)), atol=1e-6)
    psi = kin.ee_yaw(q)
    np.testing.assert_allclose(obs[L["ee_yaw_cs"]], [np.cos(psi), np.sin(psi)], atol=1e-6)
    assert np.all(obs[L["cmd_track_err"]] == 0.0)
    np.testing.assert_allclose(obs[L["grip_cmd"]], lin_norm(0.5, 0.0, 0.65), atol=1e-6)
    np.testing.assert_allclose(obs[L["latched_cube_xy"]], lin_norm([0.30, 0.02], WS_LO[:2], WS_HI[:2]), atol=1e-6)
    np.testing.assert_allclose(obs[L["latched_cube_yaw4"]], [np.cos(1.2), np.sin(1.2)], atol=1e-6)
    np.testing.assert_allclose(obs[L["rel_cube_tcp_xy"]], np.clip((np.array([0.30, 0.02]) - tcp[:2]) / 0.2, -1, 1), atol=1e-6)
    np.testing.assert_allclose(obs[L["rel_tgt_cube_xy"]], np.clip((TARGET_XY - [0.30, 0.02]) / 0.2, -1, 1), atol=1e-6)
    np.testing.assert_allclose(obs[L["rel_tgt_tcp_xy"]], np.clip((TARGET_XY - tcp[:2]) / 0.2, -1, 1), atol=1e-6)
    assert obs[L["latch_flag"]][0] == -1.0
    assert np.all(obs[L["prev_action"]] == 0.0)
    assert obs[L["elapsed_time"]][0] == -1.0


def test_history_padding_exact(kin, cfg, builder, latch):
    sh = SafetyShield(kin, cfg["shield"], cfg["action"]["scale"])
    rng = np.random.default_rng(20)
    q0 = kin.ready_pose()
    obs0 = builder.reset(q0, q0, latch)
    qn0 = lin_norm(q0, kin.ranges[:, 0], kin.ranges[:, 1])
    gn0 = lin_norm(q0[5], 0.0, 0.65)
    snap0 = np.r_[qn0, gn0, np.zeros(6)].astype(np.float32)
    np.testing.assert_array_equal(obs0[40:53], snap0)
    np.testing.assert_array_equal(obs0[53:66], snap0)

    a0 = rng.uniform(-1, 1, 6)
    q1 = sh.step(a0, q0, q0).q_next
    obs1 = builder.step(q1, q1, latch, a0, 0.1)
    np.testing.assert_array_equal(obs1[40:53], snap0)
    np.testing.assert_array_equal(obs1[53:66], snap0)
    np.testing.assert_allclose(obs1[33:39], a0, atol=1e-6)
    np.testing.assert_allclose(
        obs1[6:12], np.clip(((q1 - q0) / 0.1) / np.asarray(cfg["shield"]["max_vel"]), -1, 1), atol=1e-6
    )

    a1 = rng.uniform(-1, 1, 6)
    q2 = sh.step(a1, q1, q1).q_next
    obs2 = builder.step(q2, q2, latch, a1, 0.2)
    snap1 = np.r_[lin_norm(q1, kin.ranges[:, 0], kin.ranges[:, 1]), lin_norm(q1[5], 0.0, 0.65), a0]
    np.testing.assert_allclose(obs2[40:53], snap1, atol=1e-6)
    np.testing.assert_array_equal(obs2[53:66], snap0)
    np.testing.assert_allclose(obs2[33:39], a1, atol=1e-6)
    # current frame of t=1 equals snap(1) content where it overlaps
    np.testing.assert_allclose(obs1[0:6], obs2[40:46], atol=1e-6)

    a2 = rng.uniform(-1, 1, 6)
    q3 = sh.step(a2, q2, q2).q_next
    obs3 = builder.step(q3, q3, latch, a2, 0.3)
    np.testing.assert_allclose(obs3[53:66], snap1, atol=1e-6)
    np.testing.assert_allclose(obs3[46:53], np.r_[lin_norm(q2[5], 0.0, 0.65), a1], atol=1e-6)


def test_random_rollout_bounds(kin, cfg, builder, latch):
    sh = SafetyShield(kin, cfg["shield"], cfg["action"]["scale"])
    rng = np.random.default_rng(21)
    cube_xy = np.array([0.30, 0.02])
    q = kin.ready_pose()
    obs = builder.reset(q, q, latch)
    for t in range(300):
        assert obs.shape == (66,) and obs.dtype == np.float32
        assert np.all(np.isfinite(obs)) and np.all(np.abs(obs) <= 1.0)
        a = rng.uniform(-1.5, 1.5, 6)
        q = sh.step(a, q, q).q_next
        latch.update(kin.fk_tcp(q), cube_xy, cube_xy + rng.normal(0, 0.001, 2), 0.3 + rng.normal(0, 0.05))
        obs = builder.step(q, q, latch, a, 0.1 * (t + 1))
    assert obs[39] == 1.0  # t = 30 s


def test_vision_latch_rule(cfg):
    lt = VisionLatch(cfg["vision"])
    cube = np.array([0.30, 0.00])
    lt.reset(cube, 0.1)
    assert not lt.is_latched

    # far from the cube -> live update
    lt.update(np.array([0.20 + 0.0, 0.10, 0.05]), cube, [0.301, 0.001], 0.2)
    assert not lt.is_latched and np.allclose(lt.xy, [0.301, 0.001]) and lt.yaw == 0.2

    # near (d_xy < 0.09) and outside the ready zone -> keep, latched
    lt.update(np.array([0.29, 0.01, 0.05]), cube, [0.5, 0.5], 1.0)
    assert lt.is_latched and np.allclose(lt.xy, [0.301, 0.001]) and lt.yaw == 0.2

    # near but in the ready zone (x <= 0.235, z >= 0.12) -> update
    lt.update(np.array([0.23, 0.0, 0.14]), np.array([0.25, 0.0]), [0.251, 0.0], 0.4)
    assert not lt.is_latched and np.allclose(lt.xy, [0.251, 0.0]) and lt.yaw == 0.4

    # near, x ok but too low -> latched
    lt.update(np.array([0.23, 0.0, 0.10]), np.array([0.25, 0.0]), [0.9, 0.9], 0.9)
    assert lt.is_latched and np.allclose(lt.xy, [0.251, 0.0])

    # force overrides
    lt.update(np.array([0.29, 0.01, 0.05]), cube, [0.31, 0.02], 0.7, force=True)
    assert not lt.is_latched and np.allclose(lt.xy, [0.31, 0.02]) and lt.yaw == 0.7

    # just beyond the unlatch radius updates again
    lt.update(np.array([0.30 + 0.0905, 0.0, 0.05]), cube, [0.32, 0.0], 0.0)
    assert not lt.is_latched


def test_latch_flag_in_obs(kin, builder, cfg):
    lt = VisionLatch(cfg["vision"])
    q = kin.ready_pose()
    lt.reset([0.30, 0.0], 0.0)
    builder.reset(q, q, lt)
    lt.is_latched = True
    obs = builder.step(q, q, lt, np.zeros(6), 0.1)
    assert obs[32] == 1.0


def test_no_mujoco_dependency():
    import pure_rl.observation as obs_mod
    import pure_rl.shield as shield_mod

    for mod in (obs_mod, shield_mod):
        src = inspect.getsource(mod)
        assert "import mujoco" not in src
        assert "mujoco." not in src
        for legacy in ("phase1", "phase2", "pick_place", "real_deploy"):
            assert f"import {legacy}" not in src and f"from {legacy}" not in src
