"""Tests for pure_rl.policy (asymmetric LayerNorm SAC). CPU, fast, no real env."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch as th
from stable_baselines3 import SAC
from torch import nn

from pure_rl import ACTION_DIM, ACTOR_DIM, PRIV_DIM
from pure_rl.policy import (
    AsymmetricLayerNormSACPolicy,
    load_policy_cpu,
    make_action_space,
    make_observation_space,
    predict_actor_only,
    verify_actor_isolation,
)


class DummyEnv(gym.Env):
    def __init__(self, ep_len: int = 20) -> None:
        self.observation_space = make_observation_space()
        self.action_space = make_action_space()
        self.ep_len = ep_len
        self._t = 0

    def _obs(self):
        return {
            "actor": self.np_random.uniform(-1, 1, ACTOR_DIM).astype(np.float32),
            "priv": self.np_random.uniform(-1, 1, PRIV_DIM).astype(np.float32),
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._t = 0
        return self._obs(), {}

    def step(self, action):
        self._t += 1
        reward = float(self.np_random.uniform(-1, 1))
        return self._obs(), reward, False, self._t >= self.ep_len, {}


@pytest.mark.parametrize("n_critics", [2, 5])
def test_asymmetric_layernorm_policy(n_critics, tmp_path):
    model = SAC(
        AsymmetricLayerNormSACPolicy,
        DummyEnv(),
        policy_kwargs={"net_arch": [64, 64], "n_critics": n_critics},
        learning_starts=50,
        buffer_size=1000,
        batch_size=32,
        device="cpu",
        seed=0,
    )
    model.learn(200)

    info = verify_actor_isolation(model)
    assert info["max_critic_sensitivity"] == 0.0
    assert info["max_actor_only_mismatch"] < 1e-6
    assert info["actor_input_dim"] == ACTOR_DIM == 66
    assert info["critic_input_dim"] == ACTOR_DIM + PRIV_DIM == 91
    assert info["n_critics"] == n_critics
    assert info["actor_layernorms"] == 2
    assert info["critic_layernorms"] == n_critics * 2

    # every Q net's first Linear sees actor + priv + action
    for q_net in model.policy.critic.q_networks:
        first = next(m for m in q_net.modules() if isinstance(m, nn.Linear))
        assert first.in_features == 91 + ACTION_DIM
    first_actor = next(m for m in model.policy.actor.latent_pi.modules() if isinstance(m, nn.Linear))
    assert first_actor.in_features == 66

    # critic actually uses priv
    rng = np.random.default_rng(0)
    actor_obs = th.as_tensor(rng.uniform(-1, 1, (4, ACTOR_DIM)), dtype=th.float32)
    priv_a = th.as_tensor(rng.uniform(-1, 1, (4, PRIV_DIM)), dtype=th.float32)
    priv_b = th.as_tensor(rng.uniform(-1, 1, (4, PRIV_DIM)), dtype=th.float32)
    act = th.as_tensor(rng.uniform(-1, 1, (4, ACTION_DIM)), dtype=th.float32)
    model.policy.set_training_mode(False)
    with th.no_grad():
        qa = th.cat(model.policy.critic({"actor": actor_obs, "priv": priv_a}, act), dim=1)
        qb = th.cat(model.policy.critic({"actor": actor_obs, "priv": priv_b}, act), dim=1)
    assert qa.shape == (4, n_critics)
    assert float((qa - qb).abs().max()) > 1e-6

    # save -> load_policy_cpu round trip
    path = tmp_path / "m.zip"
    model.save(path)
    loaded = load_policy_cpu(path)
    assert isinstance(loaded.policy, AsymmetricLayerNormSACPolicy)
    verify_actor_isolation(loaded)
    for _ in range(16):
        obs = rng.uniform(-1, 1, ACTOR_DIM).astype(np.float32)
        a0 = predict_actor_only(model, obs)
        a1 = predict_actor_only(loaded, {"actor": obs})
        assert a0.shape == (ACTION_DIM,)
        assert np.max(np.abs(a0 - a1)) < 1e-6
