"""Training-only start states: validity, no free milestone, zero-action stillness."""

from __future__ import annotations

import numpy as np
import pytest

from pure_rl.env import PickPlace10HzEnv

N_SEEDS = 20


@pytest.fixture(scope="module")
def env(cfg):
    e = PickPlace10HzEnv(cfg)
    yield e
    e.close()


@pytest.mark.parametrize("kind", ["pre_grasp", "grasped", "above_target"])
def test_start_state_validity(env, kind):
    ok = 0
    for s in range(5000, 5000 + N_SEEDS):
        _, info = env.reset(seed=s, options={"start": kind})
        if info["start_kind"] != kind:
            continue
        ok += 1
        c = env.mon.contacts(env.data)
        assert not c["robot_obstacle"]
        assert env.data.time == 0.0
        held = kind in ("grasped", "above_target")
        assert env.judge.has_lifted == held
        if held:
            assert c["fixed"] and c["moving"]
            assert env.mon.cube_bottom_above_surface(env.data) >= 0.015
            assert info["stage"] >= 2
        else:
            assert not c["robot_cube"]
            assert info["stage"] == 0

        q0 = env.q_cmd.copy()
        lift_bonus = 0.0
        for _ in range(5):
            _, _, te, tr, inf = env.step(np.zeros(6))
            lift_bonus += inf["reward_terms"]["lift_bonus"]
            assert np.max(np.abs(env.q_cmd - q0)) < 1e-9
        assert lift_bonus == 0.0  # the one-time lift milestone is never paid for a free start
    assert ok >= int(0.95 * N_SEEDS)


def test_unknown_kind_rejected(env):
    with pytest.raises(KeyError):
        env.reset(seed=1, options={"start": "teleport_to_goal"})
