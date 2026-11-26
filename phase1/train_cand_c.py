#!/usr/bin/env python3
"""Phase 1 Pilot: Train & Evaluate Candidate C (4-Step 6D Skill Parameter SAC + Soft-Drop).

- Hybrid compute: CPU SubprocVecEnv (8 workers) for MuJoCo rollouts + GTX 1660 Ti CUDA
  for SAC network updates (with automatic CPU fallback).
- Training seeds strictly >= 1000 (NEVER 0..9 or 100..129).
- Evaluation strictly on dev seeds 100..129 under both:
  1) Clean (Nominal, DR OFF)
  2) Sim-to-Real Stress Test (+-5 mm XY bias/noise, +-10 deg yaw, +-30% friction, 50 ms latency)
- Explicitly reloads the saved .zip policy via SAC.load() before final evaluation.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import SubprocVecEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv

DEV_SEEDS = list(range(100, 130))  # Dev-only validation seeds (NEVER 0..9)
MODEL_OUT = REPO_ROOT / "models_rl" / "cand_c_sac.zip"
RESULTS_OUT = REPO_ROOT / "results" / "phase1_cand_c_eval.json"


def make_train_env(rank: int, base_seed: int = 10000) -> Callable[[], PickPlaceSkill6DEnv]:
    def _init() -> PickPlaceSkill6DEnv:
        env = PickPlaceSkill6DEnv(
            dr_config=DRConfig.train_dr(),
            train_seed_offset=base_seed + rank * 1000,
        )
        return env
    return _init


def _eval_worker(args: tuple[str | None, str, int]) -> dict[str, Any]:
    """Evaluate either zero-action baseline (model_path=None) or reloaded SAC model on 1 seed."""
    model_path, mode, seed = args
    dr = DRConfig.clean() if mode == "clean" else DRConfig.stress_eval()
    env = PickPlaceSkill6DEnv(dr_config=dr)

    policy = None
    if model_path is not None:
        # CPU inference inside worker avoids 8x CUDA context memory overhead
        policy = SAC.load(model_path, device="cpu")

    obs, _ = env.reset(seed=seed)
    total_rew = 0.0
    actions = []
    done = False
    info: dict[str, Any] = {}
    while not done:
        if policy is None:
            act = np.zeros(6, dtype=np.float32)
        else:
            act, _ = policy.predict(obs, deterministic=True)
        actions.append([float(x) for x in act])
        obs, rew, term, trunc, info = env.step(act)
        total_rew += float(rew)
        done = bool(term or trunc)

    info["seed"] = seed
    info["mode"] = mode
    info["total_reward"] = total_rew
    info["actions"] = actions
    return info


def evaluate_policy(model_path: str | None, mode: str, label: str) -> dict[str, Any]:
    dr = DRConfig.clean() if mode == "clean" else DRConfig.stress_eval()
    env = PickPlaceSkill6DEnv(dr_config=dr)
    policy = SAC.load(model_path, device="cpu") if model_path is not None else None

    trials = []
    for seed in DEV_SEEDS:
        obs, _ = env.reset(seed=seed)
        total_rew = 0.0
        actions = []
        done = False
        info: dict[str, Any] = {}
        while not done:
            if policy is None:
                act = np.zeros(6, dtype=np.float32)
            else:
                act, _ = policy.predict(obs, deterministic=True)
            actions.append([float(x) for x in act])
            obs, rew, term, trunc, info = env.step(act)
            total_rew += float(rew)
            done = bool(term or trunc)
        info["seed"] = seed
        info["mode"] = mode
        info["total_reward"] = total_rew
        info["actions"] = actions
        trials.append(info)

    n = len(trials)
    succ = [t for t in trials if t["is_success"]]
    margins = [t["margin_mm"] for t in trials if t["margin_mm"] > -50.0]
    yaws = [t["final_abs_ym90_deg"] for t in trials if t["margin_mm"] > -50.0]
    times = [t["elapsed_time_s"] for t in succ]
    mon_clrs = [t["min_monitor_clear_mm"] for t in trials if t["min_monitor_clear_mm"] < 900.0]

    funnel_rates = {
        k: sum(t["funnel"][k] for t in trials) / n
        for k in ("reach", "grasp", "lift", "transport", "release", "hold2s")
    }
    summary = {
        "label": label,
        "mode": mode,
        "n": n,
        "success_rate": len(succ) / n,
        "margin_mm_mean": float(np.mean(margins)) if margins else -99.0,
        "margin_mm_min": float(np.min(margins)) if margins else -99.0,
        "final_abs_ym90_deg_mean": float(np.mean(yaws)) if yaws else 45.0,
        "final_abs_ym90_deg_max": float(np.max(yaws)) if yaws else 45.0,
        "elapsed_time_s_mean": float(np.mean(times)) if times else 0.0,
        "abnormal_collision_rate": sum(t["abnormal_collision"] for t in trials) / n,
        "monitor_hit_rate": sum(t["monitor_hit"] for t in trials) / n,
        "min_monitor_clear_mm_min": float(np.min(mon_clrs)) if mon_clrs else 999.0,
        "total_reward_mean": float(np.mean([t["total_reward"] for t in trials])),
        "funnel_rates": funnel_rates,
        "trials": trials,
    }
    print(
        f"[{label:22s} | {mode:6s}] "
        f"Succ={summary['success_rate']*100:5.1f}% | "
        f"Margin={summary['margin_mm_mean']:+5.2f}mm (min {summary['margin_mm_min']:+5.2f}) | "
        f"|yaw|={summary['final_abs_ym90_deg_mean']:4.2f}° | "
        f"Time={summary['elapsed_time_s_mean']:4.2f}s | "
        f"Col={summary['abnormal_collision_rate']*100:4.1f}% | "
        f"MonClr={summary['min_monitor_clear_mm_min']:5.1f}mm | "
        f"Rew={summary['total_reward_mean']:+6.2f}"
    )
    return summary


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    n_envs = 8
    total_timesteps = 12000  # 3,000 full 4-step pick-and-place episodes with DR

    print(f"=== Phase 1 Candidate C Pilot (device={device} [{dev_name}], SubprocVecEnv={n_envs}, steps={total_timesteps}) ===")

    # 1. Pre-training baseline (zero-action prior a=0) on Seed 100..129
    print("\n--- 1. Pre-Training Zero-Action Prior Baseline (Seed 100..129) ---")
    base_clean = evaluate_policy(None, "clean", "ZeroAction-Prior")
    base_stress = evaluate_policy(None, "stress", "ZeroAction-Prior")

    # 2. Train SAC with DR (hybrid CPU SubprocVecEnv + GPU CUDA updates)
    print("\n--- 2. Training Candidate C SAC (4-Step 6D Skill MDP + DR) ---")
    t_train0 = time.perf_counter()
    vec_env = SubprocVecEnv([make_train_env(i) for i in range(n_envs)])
    model = SAC(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        buffer_size=50_000,
        learning_starts=400,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=8,
        ent_coef="auto_0.05",
        target_entropy=-3.0,
        policy_kwargs={"net_arch": [256, 256]},
        device=device,
        seed=42,
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps, log_interval=50)
    train_elapsed_s = time.perf_counter() - t_train0
    vec_env.close()

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_OUT))
    print(f"Saved trained SAC model to {MODEL_OUT} (train time: {train_elapsed_s:.1f}s)")

    # 3. Reload saved .zip policy and evaluate on Seed 100..129 (clean & Sim2Real stress)
    print("\n--- 3. Post-Training Reloaded SAC Evaluation (Seed 100..129) ---")
    rl_clean = evaluate_policy(str(MODEL_OUT), "clean", "CandC-SAC-Reloaded")
    rl_stress = evaluate_policy(str(MODEL_OUT), "stress", "CandC-SAC-Reloaded")

    total_elapsed_s = time.perf_counter() - t0
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "candidate": "C (S08+S14: 4-Step 6D Skill Parameter SAC + Soft-Drop)",
        "device": device,
        "device_name": dev_name,
        "n_envs": n_envs,
        "total_timesteps": total_timesteps,
        "train_elapsed_s": train_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "dev_seeds": DEV_SEEDS,
        "model_path": str(MODEL_OUT),
        "evaluations": {
            "baseline_clean": {k: v for k, v in base_clean.items() if k != "trials"},
            "baseline_stress": {k: v for k, v in base_stress.items() if k != "trials"},
            "rl_clean": {k: v for k, v in rl_clean.items() if k != "trials"},
            "rl_stress": {k: v for k, v in rl_stress.items() if k != "trials"},
        },
        "rl_clean_trials": rl_clean["trials"],
        "rl_stress_trials": rl_stress["trials"],
    }
    RESULTS_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nTotal elapsed: {total_elapsed_s:.1f}s | Saved: {RESULTS_OUT}")


if __name__ == "__main__":
    main()
