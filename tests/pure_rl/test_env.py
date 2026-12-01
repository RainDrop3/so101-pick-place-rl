"""Integration tests for PickPlace10HzEnv (physics, CPU)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from pure_rl import ACTOR_DIM, PRIV_DIM
from pure_rl.env import PickPlace10HzEnv
from pure_rl.kinematics import WS_HI, WS_LO, lin_norm


@pytest.fixture(scope="module")
def env(cfg):
    e = PickPlace10HzEnv(cfg)
    yield e
    e.close()


def test_spaces_and_obs_ranges(env):
    obs, info = env.reset(seed=100)
    assert obs["actor"].shape == (ACTOR_DIM,) and obs["priv"].shape == (PRIV_DIM,)
    assert obs["actor"].dtype == np.float32 and obs["priv"].dtype == np.float32
    assert info["start_kind"] == "ready"
    rng = np.random.default_rng(0)
    for _ in range(80):
        obs, r, te, tr, inf = env.step(rng.uniform(-1, 1, 6))
        assert env.observation_space.contains(obs)
        assert np.isfinite(r)
        assert set(inf["reward_terms"]) >= {"progress", "time", "success"}
        if te or tr:
            break


def test_zero_action_never_moves_and_times_out(env):
    env.reset(seed=101)
    q0 = env.q_cmd.copy()
    for i in range(400):
        obs, r, te, tr, info = env.step(np.zeros(6))
        assert np.max(np.abs(env.q_cmd - q0)) < 1e-9
        if te or tr:
            break
    assert tr and not te
    assert i + 1 == env.max_steps
    assert info["termination_reason"] == "time_limit"
    assert not info["is_success"] and not info["is_success_rule"]
    assert abs(env.data.time - 30.0) < 1e-6
    assert info["episode_stats"]["max_stage"] == 0


def test_seed_determinism(cfg):
    a, b = PickPlace10HzEnv(cfg), PickPlace10HzEnv(cfg)
    oa, _ = a.reset(seed=123)
    ob, _ = b.reset(seed=123)
    assert a.spawn == b.spawn
    np.testing.assert_array_equal(oa["actor"], ob["actor"])
    rng = np.random.default_rng(5)
    for _ in range(20):
        act = rng.uniform(-1, 1, 6)
        oa, ra, *_ = a.step(act)
        ob, rb, *_ = b.step(act)
    np.testing.assert_array_equal(oa["actor"], ob["actor"])
    assert ra == rb


def test_dr_does_not_change_spawn(cfg):
    clean = PickPlace10HzEnv(cfg, dr="clean")
    hard = PickPlace10HzEnv(cfg, dr="hard_stress")
    clean.reset(seed=107)
    hard.reset(seed=107)
    assert clean.spawn == hard.spawn


def test_hard_stress_dr_sample_and_encoder_frame(cfg):
    env = PickPlace10HzEnv(cfg, dr="hard_stress")
    obs, _ = env.reset(seed=110)
    s = env.dr_sample
    assert s.delay_substeps == 40 and abs(s.vel_scale - 0.7) < 1e-12
    assert np.any(np.abs(s.joint_zero_bias[:5]) > 0) and s.joint_zero_bias[5] == 0.0
    # encoders read the ready pose (up to ~0.02 deg gravity sag) although physical joints are offset by up to 1 deg
    np.testing.assert_allclose(env.q_meas(), env.q_ready, atol=2e-3)
    # actor TCP feature comes from FK(q_meas), not from the simulator's true site position
    tcp_feat = lin_norm(env.kin.fk_tcp(env.q_meas()), WS_LO, WS_HI)
    np.testing.assert_allclose(obs["actor"][12:15], tcp_feat, atol=1e-6)
    true_feat = lin_norm(env.mon.tcp_pos(env.data), WS_LO, WS_HI)
    assert np.max(np.abs(true_feat - tcp_feat)) > 1e-4


def test_reset_mix_sampling(cfg):
    env = PickPlace10HzEnv(cfg, reset_mix={"ready": 0.5, "grasped": 0.5})
    kinds = {env.reset(seed=300 + i)[1]["start_kind"] for i in range(12)}
    assert kinds == {"ready", "grasped"}
    env.set_reset_mix(None)
    assert env.reset(seed=400)[1]["start_kind"] == "ready"


def test_step_timing(env):
    env.reset(seed=102)
    rng = np.random.default_rng(1)
    t = time.perf_counter()
    for _ in range(50):
        env.step(rng.uniform(-1, 1, 6))
    ms = (time.perf_counter() - t) / 50 * 1e3
    print(f"\nenv step: {ms:.2f} ms")
    if ms > 25.0:
        pytest.skip(f"slow machine ({ms:.1f} ms/step) — informational only")
