"""Asymmetric LayerNorm SAC policy for pure_rl (10 Hz, 6-DOF pick-and-place).

- Actor sees ONLY the 66D "actor" observation (real-robot sensors).
- Critic sees actor (66D) + priv (25D) = 91D (+ 6D action inside the Q nets).
- Post-linear LayerNorm in every hidden layer of the actor MLP and each Q net.

Self-contained: does not import legacy phase1/phase2 code.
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

from pure_rl import ACTION_DIM, ACTOR_DIM, PRIV_DIM


def make_observation_space() -> spaces.Dict:
    return spaces.Dict(
        {
            "actor": spaces.Box(-1.0, 1.0, shape=(ACTOR_DIM,), dtype=np.float32),
            "priv": spaces.Box(-1.0, 1.0, shape=(PRIV_DIM,), dtype=np.float32),
        }
    )


def make_action_space() -> spaces.Box:
    return spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)


class ActorOnlyExtractor(BaseFeaturesExtractor):
    """Returns strictly obs["actor"] (real-robot observable features)."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        actor_space = observation_space.spaces["actor"]
        assert isinstance(actor_space, spaces.Box)
        super().__init__(observation_space, features_dim=int(np.prod(actor_space.shape)))

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return observations["actor"].flatten(start_dim=1)


class CriticConcatExtractor(BaseFeaturesExtractor):
    """Returns cat(obs["actor"], obs["priv"]) (asymmetric critic input)."""

    def __init__(self, observation_space: spaces.Dict) -> None:
        actor_space = observation_space.spaces["actor"]
        priv_space = observation_space.spaces["priv"]
        assert isinstance(actor_space, spaces.Box) and isinstance(priv_space, spaces.Box)
        features_dim = int(np.prod(actor_space.shape)) + int(np.prod(priv_space.shape))
        super().__init__(observation_space, features_dim=features_dim)

    def forward(self, observations: dict[str, th.Tensor]) -> th.Tensor:
        return th.cat(
            [observations["actor"].flatten(start_dim=1), observations["priv"].flatten(start_dim=1)],
            dim=1,
        )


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
    """ContinuousCritic with post-linear LayerNorm in each of the n_critics Q nets."""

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
        # Build the parent with zero Q nets, then add our own LayerNorm Q nets.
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
    """Asymmetric (66D actor / 91D critic) SAC policy with LayerNorm MLPs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs["share_features_extractor"] = False
        kwargs["features_extractor_class"] = ActorOnlyExtractor
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor: BaseFeaturesExtractor | None = None) -> Actor:
        actor_ext = ActorOnlyExtractor(self.observation_space)
        actor_kwargs = self._update_features_extractor(self.actor_kwargs, actor_ext)
        return LayerNormActor(**actor_kwargs).to(self.device)

    def make_critic(self, features_extractor: BaseFeaturesExtractor | None = None) -> ContinuousCritic:
        critic_ext = CriticConcatExtractor(self.observation_space)
        critic_kwargs = self._update_features_extractor(self.critic_kwargs, critic_ext)
        return LayerNormContinuousCritic(**critic_kwargs).to(self.device)


def load_policy_cpu(model_path: Any) -> Any:
    """Load a saved SAC model with AsymmetricLayerNormSACPolicy purely on CPU."""
    from stable_baselines3 import SAC
    from stable_baselines3.common.buffers import DictReplayBuffer
    from stable_baselines3.common.type_aliases import TrainFreq, TrainFrequencyUnit

    th.set_num_threads(1)
    return SAC.load(
        str(model_path),
        device="cpu",
        custom_objects={
            "policy_class": AsymmetricLayerNormSACPolicy,
            "lr_schedule": lambda _: 0.0,
            "observation_space": make_observation_space(),
            "action_space": make_action_space(),
            "replay_buffer_class": DictReplayBuffer,
            "train_freq": TrainFreq(1, TrainFrequencyUnit.STEP),
        },
    )


def predict_actor_only(model: Any, obs: np.ndarray | dict[str, np.ndarray]) -> np.ndarray:
    """Deterministic action tanh(mu(latent_pi(actor_obs))) from a 1D actor observation."""
    actor_obs = obs["actor"] if isinstance(obs, dict) else obs
    obs_arr = np.asarray(actor_obs, dtype=np.float32)
    policy = model.policy
    dim = int(policy.actor.features_extractor.features_dim)
    assert obs_arr.shape == (dim,), f"Actor expects {dim}D obs, got {obs_arr.shape}"
    policy.set_training_mode(False)
    with th.no_grad():
        obs_tensor = th.as_tensor(obs_arr, device=policy.device).unsqueeze(0)
        latent_pi = policy.actor.latent_pi(obs_tensor)
        mean_actions = policy.actor.mu(latent_pi)
        action = th.tanh(mean_actions).cpu().numpy()[0]
    return action.astype(np.float32)


def verify_actor_isolation(model: Any, n_checks: int = 64) -> dict[str, Any]:
    """Verify the actor ignores priv, and LayerNorm counts match net_arch / n_critics."""
    policy = model.policy
    actor_dim = int(policy.actor.features_extractor.features_dim)
    critic_dim = int(policy.critic.features_extractor.features_dim)
    priv_dim = critic_dim - actor_dim
    rng = np.random.default_rng(2026)
    max_critic_sensitivity = 0.0
    max_actor_only_mismatch = 0.0
    for _ in range(n_checks):
        actor_obs = rng.uniform(-1.0, 1.0, size=(actor_dim,)).astype(np.float32)
        priv_a = rng.uniform(-1.0, 1.0, size=(priv_dim,)).astype(np.float32)
        priv_b = rng.uniform(-1.0, 1.0, size=(priv_dim,)).astype(np.float32)
        priv_z = np.zeros(priv_dim, dtype=np.float32)

        act_a, _ = model.predict({"actor": actor_obs, "priv": priv_a}, deterministic=True)
        act_b, _ = model.predict({"actor": actor_obs, "priv": priv_b}, deterministic=True)
        act_z, _ = model.predict({"actor": actor_obs, "priv": priv_z}, deterministic=True)
        act_only = predict_actor_only(model, actor_obs)

        max_critic_sensitivity = max(
            max_critic_sensitivity,
            float(np.max(np.abs(act_a - act_b))),
            float(np.max(np.abs(act_a - act_z))),
        )
        max_actor_only_mismatch = max(
            max_actor_only_mismatch, float(np.max(np.abs(act_a - act_only)))
        )

    n_critics = int(policy.critic.n_critics)
    net_arch = policy.net_arch
    n_pi = len(net_arch["pi"]) if isinstance(net_arch, dict) else len(net_arch)
    n_qf = len(net_arch["qf"]) if isinstance(net_arch, dict) else len(net_arch)
    actor_lns = sum(isinstance(m, nn.LayerNorm) for m in policy.actor.modules())
    critic_lns = sum(isinstance(m, nn.LayerNorm) for m in policy.critic.modules())
    critic_tgt_lns = sum(isinstance(m, nn.LayerNorm) for m in policy.critic_target.modules())

    assert max_critic_sensitivity == 0.0, f"Actor leaked priv obs! diff={max_critic_sensitivity}"
    assert max_actor_only_mismatch < 1e-6, f"Actor-only mismatch! diff={max_actor_only_mismatch}"
    assert actor_lns == n_pi, f"actor LayerNorms {actor_lns} != {n_pi}"
    assert critic_lns == n_critics * n_qf, f"critic LayerNorms {critic_lns} != {n_critics * n_qf}"
    assert critic_tgt_lns == n_critics * n_qf, (
        f"critic_target LayerNorms {critic_tgt_lns} != {n_critics * n_qf}"
    )
    return {
        "max_critic_sensitivity": max_critic_sensitivity,
        "max_actor_only_mismatch": max_actor_only_mismatch,
        "actor_input_dim": actor_dim,
        "critic_input_dim": critic_dim,
        "actor_layernorms": actor_lns,
        "critic_layernorms": critic_lns,
        "n_critics": n_critics,
    }
