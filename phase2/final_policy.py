"""CandC-Phase2-Final Policy: Asymmetric LayerNorm SAC.

Combines the two proven Phase 2 winners:
  1. Axis 1 Winner — RLPD LayerNorm Stabilization (post-linear LayerNorm in Actor & Critic MLPs)
  2. Axis 2 Winner — Asymmetric Actor-Critic (Actor: 24D real-world sensors ONLY; Critic: 24D + 9D privileged)

Strict Sim-to-Real discipline:
  - At deployment/evaluation, predict_actor_only() runs purely on 24D real-world sensors.
  - verify_actor_isolation() proves 0.0 sensitivity to critic privileged inputs and LayerNorm presence.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.policies import ContinuousCritic
from stable_baselines3.common.preprocessing import get_action_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, create_mlp
from stable_baselines3.sac.policies import Actor, MultiInputPolicy
from torch import nn


class ActorOnlyExtractor(BaseFeaturesExtractor):
    """Extracts strictly the 24D real-world 'actor' observation from Dict obs."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        actor_space = observation_space.spaces["actor"]
        assert isinstance(actor_space, spaces.Box)
        features_dim = int(np.prod(actor_space.shape))
        super().__init__(observation_space, features_dim=features_dim)

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return observations["actor"].flatten(start_dim=1)


class CriticFullExtractor(BaseFeaturesExtractor):
    """Extracts the full 33D (24D real + 9D privileged) 'critic' observation from Dict obs."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        critic_space = observation_space.spaces["critic"]
        assert isinstance(critic_space, spaces.Box)
        features_dim = int(np.prod(critic_space.shape))
        super().__init__(observation_space, features_dim=features_dim)

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return observations["critic"].flatten(start_dim=1)


class LayerNormActor(Actor):
    """SAC Actor with post-linear LayerNorm (Linear -> LayerNorm -> Activation)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        latent_pi_net = create_mlp(
            self.features_dim,
            -1,
            self.net_arch,
            self.activation_fn,
            post_linear_modules=[nn.LayerNorm],
        )
        self.latent_pi = nn.Sequential(*latent_pi_net)


class LayerNormContinuousCritic(ContinuousCritic):
    """ContinuousCritic with post-linear LayerNorm in every Q-network."""

    def __init__(
        self,
        observation_space: spaces.Space,
        action_space: spaces.Box,
        net_arch: list[int],
        features_extractor: BaseFeaturesExtractor,
        features_dim: int,
        activation_fn: type[nn.Module] = nn.ReLU,
        normalize_images: bool = True,
        n_critics: int = 2,
        share_features_extractor: bool = True,
    ) -> None:
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            net_arch=[],
            features_extractor=features_extractor,
            features_dim=features_dim,
            activation_fn=activation_fn,
            normalize_images=normalize_images,
            n_critics=0,
            share_features_extractor=share_features_extractor,
        )
        action_dim = get_action_dim(self.action_space)
        self.n_critics = n_critics
        self.q_networks = []
        for idx in range(n_critics):
            q_net_list = create_mlp(
                features_dim + action_dim,
                1,
                net_arch,
                activation_fn,
                post_linear_modules=[nn.LayerNorm],
            )
            q_net = nn.Sequential(*q_net_list)
            self.add_module(f"qf{idx}", q_net)
            self.q_networks.append(q_net)


class AsymmetricLayerNormSACPolicy(MultiInputPolicy):
    """Combined Phase 2 Policy: Asymmetric (24D Actor / 33D Critic) + LayerNorm MLPs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["share_features_extractor"] = False
        kwargs["features_extractor_class"] = ActorOnlyExtractor
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        actor_ext = ActorOnlyExtractor(self.observation_space)
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, actor_ext)
        return LayerNormActor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: BaseFeaturesExtractor | None = None) -> ContinuousCritic:
        critic_ext = CriticFullExtractor(self.observation_space)
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, critic_ext)
        return LayerNormContinuousCritic(**critic_kwargs).to(self.device)


def load_policy_cpu(model_path: str | Any) -> Any:
    """Load AsymmetricLayerNormSACPolicy purely on CPU across Python 3.10-3.13 / NumPy / Torch versions."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.buffers import DictReplayBuffer
    from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit

    th.set_num_threads(1)
    obs_space = spaces.Dict({
        "actor": spaces.Box(-1.0, 1.0, shape=(24,), dtype=np.float32),
        "critic": spaces.Box(-1.0, 1.0, shape=(33,), dtype=np.float32),
    })
    act_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
    return SAC.load(
        str(model_path),
        device="cpu",
        custom_objects={
            "policy_class": AsymmetricLayerNormSACPolicy,
            "lr_schedule": lambda _: 0.0,
            "observation_space": obs_space,
            "action_space": act_space,
            "replay_buffer_class": DictReplayBuffer,
            "train_freq": TrainFreq(1, TrainFrequencyUnit.STEP),
        },
    )


def predict_actor_only(model: Any, obs: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
    """Deterministic inference using strictly 24D real-world actor observation."""
    actor_obs = obs["actor"] if isinstance(obs, dict) else obs
    obs_arr = np.asarray(actor_obs, dtype=np.float32)
    assert obs_arr.shape == (24,), f"Actor expects 24D real-world obs, got {obs_arr.shape}"
    policy = model.policy
    policy.set_training_mode(False)
    with th.no_grad():
        obs_tensor = th.as_tensor(obs_arr, device=policy.device).unsqueeze(0)
        latent_pi = policy.actor.latent_pi(obs_tensor)
        mean_actions = policy.actor.mu(latent_pi)
        squashed = th.tanh(mean_actions)
        action = squashed.cpu().numpy()[0]
    return action.astype(np.float32)


def verify_actor_isolation(model: Any, n_checks: int = 16) -> dict[str, Any]:
    """Verify Actor is 100% invariant to Critic privileged obs & LayerNorm layers are active."""
    rng = np.random.default_rng(2026)
    max_critic_sensitivity = 0.0
    max_24d_mismatch = 0.0
    for _ in range(n_checks):
        actor_24 = rng.uniform(-1.0, 1.0, size=(24,)).astype(np.float32)
        crit_a = rng.uniform(-1.0, 1.0, size=(33,)).astype(np.float32)
        crit_b = rng.uniform(-1.0, 1.0, size=(33,)).astype(np.float32)
        crit_z = np.zeros(33, dtype=np.float32)

        act_a, _ = model.predict({"actor": actor_24, "critic": crit_a}, deterministic=True)
        act_b, _ = model.predict({"actor": actor_24, "critic": crit_b}, deterministic=True)
        act_z, _ = model.predict({"actor": actor_24, "critic": crit_z}, deterministic=True)
        act_24 = predict_actor_only(model, actor_24)

        max_critic_sensitivity = max(
            max_critic_sensitivity,
            float(np.max(np.abs(act_a - act_b))),
            float(np.max(np.abs(act_a - act_z))),
        )
        max_24d_mismatch = max(
            max_24d_mismatch,
            float(np.max(np.abs(act_a - act_24))),
        )

    actor_lns = sum(1 for m in model.policy.actor.modules() if isinstance(m, nn.LayerNorm))
    critic_lns = sum(1 for m in model.policy.critic.modules() if isinstance(m, nn.LayerNorm))
    critic_tgt_lns = sum(1 for m in model.policy.critic_target.modules() if isinstance(m, nn.LayerNorm))
    assert max_critic_sensitivity == 0.0, f"Actor leaked critic obs! diff={max_critic_sensitivity}"
    assert max_24d_mismatch < 1e-6, f"24D actor-only mismatch! diff={max_24d_mismatch}"
    assert actor_lns == 2 and critic_lns == 4 and critic_tgt_lns == 4
    return {
        "max_critic_sensitivity": max_critic_sensitivity,
        "max_24d_mismatch": max_24d_mismatch,
        "actor_input_dim": int(model.policy.actor.features_extractor.features_dim),
        "critic_input_dim": int(model.policy.critic.features_extractor.features_dim),
        "actor_layernorms": actor_lns,
        "critic_layernorms": critic_lns,
    }
