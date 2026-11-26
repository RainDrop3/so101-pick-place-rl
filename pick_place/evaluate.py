"""Evaluate a trained SAC policy on Advanced Pick-and-Place.

Supports:
- --seed-set val  : Validation seeds (Seed 100~119, 20 trials) for reward comparison
- --seed-set test : Official TERM_PROJECT.pdf seeds (Seed 0~9, 10 trials)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .env import FUNNEL_STAGES, PickPlaceEnv, project_directory


def evaluate_policy(
    model: Any,
    env: PickPlaceEnv,
    seeds: list[int],
    deterministic: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run deterministic policy rollouts across the given seeds."""
    episodes: list[dict[str, Any]] = []
    funnel_counts = {k: 0 for k in FUNNEL_STAGES}
    success_count = 0
    success_times: list[float] = []
    action_smoothness: list[float] = []

    for idx, seed in enumerate(seeds, start=1):
        obs, info = env.reset(seed=int(seed))
        done = False
        ep_return = 0.0
        prev_action: np.ndarray | None = None
        deltas: list[float] = []

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            action = np.asarray(action, dtype=np.float32)
            if prev_action is not None:
                deltas.append(float(np.linalg.norm(action - prev_action)))
            prev_action = action.copy()
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += float(reward)
            done = bool(terminated or truncated)

        ok = bool(info["is_success"])
        if ok:
            success_count += 1
            success_times.append(float(info["elapsed_time_s"]))
        for k in FUNNEL_STAGES:
            if info["funnel"].get(k, False):
                funnel_counts[k] += 1
        mean_da = float(np.mean(deltas)) if deltas else 0.0
        action_smoothness.append(mean_da)

        row = {
            "trial": idx,
            "seed": int(seed),
            "spawn_x": round(float(info["spawn_x"]), 4),
            "spawn_y": round(float(info["spawn_y"]), 4),
            "spawn_yaw": round(float(info["spawn_yaw"]), 4),
            "is_success": ok,
            "termination_reason": str(info["termination_reason"]),
            "elapsed_steps": int(info["elapsed_steps"]),
            "elapsed_time_s": round(float(info["elapsed_time_s"]), 2),
            "max_lift_mm": round(float(info["max_lift_m"]) * 1000.0, 1),
            "lift_reset_count": int(info["lift_reset_count"]),
            "ep_return": round(ep_return, 3),
            "mean_action_delta": round(mean_da, 4),
        }
        for k in FUNNEL_STAGES:
            row[f"funnel_{k}"] = bool(info["funnel"].get(k, False))
        episodes.append(row)

    n = max(1, len(seeds))
    summary = {
        "num_episodes": len(seeds),
        "success_count": success_count,
        "success_rate": round(success_count / n, 4),
        "mean_success_time_s": round(float(np.mean(success_times)), 2) if success_times else None,
        "mean_action_delta": round(float(np.mean(action_smoothness)), 4),
        "funnel_counts": funnel_counts,
        "funnel_rates": {k: round(v / n, 4) for k, v in funnel_counts.items()},
    }
    return summary, episodes


def main() -> None:
    from stable_baselines3 import SAC

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="Run directory name under outputs/")
    parser.add_argument("--model", default=None, help="Explicit path to .zip policy")
    parser.add_argument("--checkpoint", default="policy_final.zip", help="Policy filename inside run dir")
    parser.add_argument("--seed-set", choices=("val", "test"), default="val")
    parser.add_argument("--reward", default=None, help="Reward name (optional; auto-read from run_config)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    root = project_directory()
    run_dir = root / "outputs" / args.run if args.run else None
    if args.model:
        model_path = Path(args.model).resolve()
    elif run_dir is not None:
        model_path = (run_dir / args.checkpoint).resolve()
    else:
        parser.error("Provide --run or --model")

    reward_name = args.reward
    if reward_name is None and run_dir is not None and (run_dir / "run_config.yaml").is_file():
        rc = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8")) or {}
        reward_name = (rc.get("effective") or {}).get("reward_scenario")

    env = PickPlaceEnv(reward_name=reward_name)
    if args.seed_set == "test":
        seeds = [int(s) for s in env.full_config["evaluation"]["seeds"]]
    else:
        seeds = [int(s) for s in env.full_config["training"]["validation_seeds"]]

    model = SAC.load(str(model_path), device=args.device)
    summary, episodes = evaluate_policy(model, env, seeds)
    env.close()

    if args.output_dir:
        out_dir = Path(args.output_dir)
    elif run_dir is not None:
        out_dir = run_dir / f"eval_{args.seed_set}"
    else:
        out_dir = root / "outputs" / f"eval_{args.seed_set}"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
        writer.writeheader()
        writer.writerows(episodes)

    print(f"=== Evaluation ({args.seed_set}, {len(seeds)} seeds) | {model_path.name} ===")
    print(f"Success: {summary['success_count']}/{summary['num_episodes']} ({100*summary['success_rate']:.1f}%)")
    print("Funnel :", " | ".join(f"{k}:{summary['funnel_counts'][k]}/{len(seeds)}" for k in FUNNEL_STAGES))
    print(f"Saved  : {out_dir}")


if __name__ == "__main__":
    main()
