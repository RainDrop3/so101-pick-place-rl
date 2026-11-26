"""Train SAC on Advanced Pick-and-Place with selectable reward scenario (s1/s2/s3)."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import time
from typing import Any

import yaml

from .env import ENVIRONMENT_VERSION, FUNNEL_STAGES, PickPlaceEnv, project_directory
from .evaluate import evaluate_policy
from .reward import REWARD_SCENARIOS


def _format_seconds(seconds: float) -> str:
    minutes, sec = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m {sec:02d}s" if hours else f"{minutes}m {sec:02d}s"


def main() -> None:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.monitor import Monitor

    parser = argparse.ArgumentParser()
    parser.add_argument("--reward", choices=tuple(REWARD_SCENARIOS), default="s2")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--val-interval", type=int, default=None)
    args = parser.parse_args()

    torch.set_num_threads(max(1, args.threads))

    root = project_directory()
    config = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")) or {}
    tr = config["training"]
    total_steps = int(tr["total_timesteps"] if args.steps is None else args.steps)
    seed = int(tr["seed"] if args.seed is None else args.seed)
    device = str(args.device or tr.get("device", "cpu"))
    val_interval = int(tr["validation_interval"] if args.val_interval is None else args.val_interval)
    val_seeds = [int(s) for s in tr["validation_seeds"]]

    run_name = args.run_name or f"{args.reward}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = root / "outputs" / run_name
    if run_dir.exists():
        parser.error(f"Run already exists: {run_dir}. Choose a new --run-name.")
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "evaluations").mkdir(parents=True)
    (run_dir / "tensorboard").mkdir(parents=True)

    shutil.copyfile(Path(__file__).with_name("reward.py"), run_dir / "reward_used.py")
    (run_dir / "run_config.yaml").write_text(
        yaml.safe_dump(
            {
                "task": config["task"],
                "training": tr,
                "effective": {
                    "reward_scenario": args.reward,
                    "total_timesteps": total_steps,
                    "seed": seed,
                    "device": device,
                    "threads": args.threads,
                    "environment_version": ENVIRONMENT_VERSION,
                },
            },
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    train_env = Monitor(
        PickPlaceEnv(reward_name=args.reward),
        filename=str(run_dir / "training.monitor.csv"),
        info_keywords=("is_success", "termination_reason", "max_lift_m"),
    )
    val_env = PickPlaceEnv(reward_name=args.reward)

    history_path = run_dir / "evaluations" / "history.csv"
    history_fields = ["step", "success_rate", "success_count", "num_episodes"] + [
        f"funnel_{k}" for k in FUNNEL_STAGES
    ]
    with history_path.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=history_fields).writeheader()

    state = {"best_score": (-1, -1, -1), "val_seconds": 0.0}

    class ProgressAndValCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.started = time.monotonic()
            self.next_prog = int(tr["progress_interval"])
            self.next_val = val_interval

        def _on_step(self) -> bool:
            if self.num_timesteps >= self.next_prog or self.num_timesteps >= total_steps:
                elapsed = time.monotonic() - self.started
                rate = self.num_timesteps / max(elapsed, 1e-9)
                eta = (total_steps - self.num_timesteps) / max(rate, 1e-9)
                print(
                    f"[{args.reward}] Step {self.num_timesteps}/{total_steps} "
                    f"({100.0 * self.num_timesteps / total_steps:.1f}%) | "
                    f"{rate:.1f} sps | elapsed {_format_seconds(elapsed)} | ETA {_format_seconds(eta)}",
                    flush=True,
                )
                while self.next_prog <= self.num_timesteps:
                    self.next_prog += int(tr["progress_interval"])

            if val_interval > 0 and self.num_timesteps >= self.next_val:
                t0 = time.monotonic()
                summary, _ = evaluate_policy(self.model, val_env, val_seeds)
                state["val_seconds"] += time.monotonic() - t0
                fc = summary["funnel_counts"]
                row = {
                    "step": self.num_timesteps,
                    "success_rate": summary["success_rate"],
                    "success_count": summary["success_count"],
                    "num_episodes": summary["num_episodes"],
                }
                for k in FUNNEL_STAGES:
                    row[f"funnel_{k}"] = fc[k]
                with history_path.open("a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=history_fields).writerow(row)

                score = (summary["success_count"], fc["release"], fc["lift"])
                if score > state["best_score"]:
                    state["best_score"] = score
                    self.model.save(str(run_dir / "policy_best"))

                funnel_str = " ".join(f"{k}:{fc[k]}" for k in FUNNEL_STAGES)
                print(
                    f"  [VAL @{self.num_timesteps}] success={summary['success_count']}/{len(val_seeds)} | {funnel_str}",
                    flush=True,
                )
                while self.next_val <= self.num_timesteps:
                    self.next_val += val_interval
            return True

    model = SAC(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=float(tr["learning_rate"]),
        buffer_size=int(tr["buffer_size"]),
        learning_starts=int(tr["learning_starts"]),
        batch_size=int(tr["batch_size"]),
        tau=float(tr["tau"]),
        gamma=float(tr["gamma"]),
        train_freq=int(tr["train_freq"]),
        gradient_steps=int(tr["gradient_steps"]),
        ent_coef=tr["ent_coef"],
        policy_kwargs={"net_arch": [int(x) for x in tr["network_architecture"]]},
        tensorboard_log=str(run_dir / "tensorboard"),
        seed=seed,
        device=device,
        verbose=1,
    )

    callbacks = CallbackList([
        CheckpointCallback(
            save_freq=int(tr["checkpoint_frequency"]),
            save_path=str(run_dir / "checkpoints"),
            name_prefix="policy",
        ),
        ProgressAndValCallback(),
    ])

    t_start = time.monotonic()
    model.learn(
        total_timesteps=total_steps,
        callback=callbacks,
        log_interval=int(tr["log_interval"]),
        tb_log_name=run_name,
    )
    total_sec = time.monotonic() - t_start
    model.save(str(run_dir / "policy_final"))

    metrics = {
        "run_name": run_name,
        "reward_scenario": args.reward,
        "steps_completed": int(model.num_timesteps),
        "training_seconds": round(total_sec, 2),
        "validation_seconds": round(state["val_seconds"], 2),
        "steps_per_second": round(model.num_timesteps / max(total_sec - state["val_seconds"], 1e-9), 2),
        "policy_final": str(run_dir / "policy_final.zip"),
        "policy_best": str(run_dir / "policy_best.zip") if (run_dir / "policy_best.zip").is_file() else None,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Done: {run_dir} ({_format_seconds(total_sec)})", flush=True)

    train_env.close()
    val_env.close()


if __name__ == "__main__":
    main()
