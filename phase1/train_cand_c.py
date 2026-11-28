#!/usr/bin/env python3
"""Phase 1 Finalization: 2-Stage Curriculum SAC + Optimal reward.py + BestModel EvalCallback.

- Stage 1 (Clean Curriculum, 6,000 steps): Locks Q-function onto exact center margin & yaw alignment.
- Stage 2 (Full Sim-to-Real DR, 10,000 steps): Fine-tunes robustness under +-5 mm XY bias/jitter,
  +-10 deg yaw noise, +-30% friction, +-20% mass, and 0..50 ms latency.
- BestModelEvalCallback periodically evaluates on dev seeds 100..129 (clean + stress) and saves
  the best checkpoint to models_rl/cand_c_sac_best.zip.
- Final verification strictly reloads models_rl/cand_c_sac_best.zip via SAC.load().
- NEVER uses final evaluation seeds 0..9.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv

DEV_SEEDS = list(range(100, 130))  # Dev-only validation seeds (NEVER 0..9)
BEST_MODEL_OUT = REPO_ROOT / "models_rl" / "cand_c_sac_best.zip"
FINAL_MODEL_OUT = REPO_ROOT / "models_rl" / "cand_c_sac.zip"
RESULTS_OUT = REPO_ROOT / "results" / "phase1_cand_c_eval.json"


def make_env(rank: int, *, use_dr: bool, base_seed: int) -> Callable[[], PickPlaceSkill6DEnv]:
    def _init() -> PickPlaceSkill6DEnv:
        return PickPlaceSkill6DEnv(
            dr_config=DRConfig.train_dr() if use_dr else DRConfig.clean(),
            train_seed_offset=base_seed + rank * 1000,
        )
    return _init


def evaluate_in_process(
    policy: SAC | None,
    mode: str,
    label: str,
    seeds: list[int] = DEV_SEEDS,
    verbose: bool = True,
    env: PickPlaceSkill6DEnv | None = None,
) -> dict[str, Any]:
    dr = DRConfig.clean() if mode == "clean" else DRConfig.stress_eval()
    if env is None:
        env = PickPlaceSkill6DEnv(dr_config=dr)
    else:
        env.dr = dr

    trials = []
    for seed in seeds:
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
    if verbose:
        print(
            f"[{label:22s} | {mode:6s}] "
            f"Succ={summary['success_rate']*100:5.1f}% | "
            f"Margin={summary['margin_mm_mean']:+5.2f}mm (min {summary['margin_mm_min']:+5.2f}) | "
            f"|yaw|={summary['final_abs_ym90_deg_mean']:4.2f}° | "
            f"Time={summary['elapsed_time_s_mean']:4.2f}s | "
            f"Col={summary['abnormal_collision_rate']*100:4.1f}% | "
            f"MonClr={summary['min_monitor_clear_mm_min']:5.1f}mm | "
            f"Rew={summary['total_reward_mean']:+6.2f}",
            flush=True,
        )
    return summary


class BestDualEvalCallback(BaseCallback):
    """Evaluate periodically on dev seeds 100..129 (clean + stress) and save best checkpoint."""

    def __init__(
        self,
        *,
        eval_freq: int,
        save_path: Path,
        stage_name: str,
        best_state: dict[str, Any],
        eval_env: PickPlaceSkill6DEnv,
        eval_seeds: list[int] = DEV_SEEDS,
    ) -> None:
        super().__init__()
        self.eval_freq = int(eval_freq)
        self.save_path = save_path
        self.stage_name = stage_name
        self.best_state = best_state
        self.eval_env = eval_env
        self.eval_seeds = eval_seeds
        self._next_eval = self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval:
            return True
        while self._next_eval <= self.num_timesteps:
            self._next_eval += self.eval_freq

        c_res = evaluate_in_process(
            self.model, "clean", f"{self.stage_name}@{self.num_timesteps}", self.eval_seeds, verbose=False, env=self.eval_env
        )
        s_res = evaluate_in_process(
            self.model, "stress", f"{self.stage_name}@{self.num_timesteps}", self.eval_seeds, verbose=False, env=self.eval_env
        )
        # Rank by combined success rate first, then combined margin & yaw alignment
        score = (
            round(c_res["success_rate"] + s_res["success_rate"], 4),
            round(0.5 * (c_res["margin_mm_mean"] + s_res["margin_mm_mean"]) - 0.1 * (c_res["final_abs_ym90_deg_mean"] + s_res["final_abs_ym90_deg_mean"]), 3),
        )
        improved = score > self.best_state["score"]
        if improved:
            self.best_state["score"] = score
            self.best_state["step"] = int(self.num_timesteps)
            self.best_state["stage"] = self.stage_name
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.save_path))
        self.best_state["history"].append({
            "stage": self.stage_name,
            "step": int(self.num_timesteps),
            "clean_succ": c_res["success_rate"],
            "stress_succ": s_res["success_rate"],
            "clean_margin_mm": c_res["margin_mm_mean"],
            "stress_margin_mm": s_res["margin_mm_mean"],
            "clean_yaw_deg": c_res["final_abs_ym90_deg_mean"],
            "stress_yaw_deg": s_res["final_abs_ym90_deg_mean"],
            "saved_best": improved,
        })
        tag = " *NEW BEST*" if improved else ""
        print(
            f"  [EVAL {self.stage_name} @{self.num_timesteps:5d}] "
            f"Clean={c_res['success_rate']*100:5.1f}% (M={c_res['margin_mm_mean']:+5.2f}mm, yaw={c_res['final_abs_ym90_deg_mean']:4.2f}°) | "
            f"Stress={s_res['success_rate']*100:5.1f}% (M={s_res['margin_mm_mean']:+5.2f}mm, yaw={s_res['final_abs_ym90_deg_mean']:4.2f}°){tag}",
            flush=True,
        )
        return True


def main() -> None:
    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    n_envs = 4            # Safe for WSL 7.6 GiB RAM alongside CUDA + eval_env
    stage1_steps = 5000   # 1,250 clean episodes
    stage2_steps = 9000   # 2,250 full-DR episodes

    print(
        f"=== Phase 1 Candidate C Final (device={device} [{dev_name}], SubprocVecEnv={n_envs}, "
        f"Curriculum={stage1_steps} clean + {stage2_steps} DR) ===",
        flush=True,
    )

    # Single reusable evaluation env (avoids reloading 297 STL meshes in parent RAM)
    shared_eval_env = PickPlaceSkill6DEnv(dr_config=DRConfig.clean())

    # 1. Pre-training Zero-Action Prior baseline on Seed 100..129
    print("\n--- 1. Pre-Training Zero-Action Prior Baseline (Seed 100..129) ---")
    base_clean = evaluate_in_process(None, "clean", "ZeroAction-Prior", env=shared_eval_env)
    base_stress = evaluate_in_process(None, "stress", "ZeroAction-Prior", env=shared_eval_env)

    best_state: dict[str, Any] = {"score": (-1.0, -999.0), "step": 0, "stage": "", "history": []}

    # 2. Stage 1: Clean Curriculum
    print(f"\n--- 2. Stage 1: Clean Curriculum Training ({stage1_steps} steps) ---", flush=True)
    t_train0 = time.perf_counter()
    env_s1 = SubprocVecEnv([make_env(i, use_dr=False, base_seed=20000) for i in range(n_envs)])
    model = SAC(
        "MlpPolicy",
        env_s1,
        learning_rate=3e-4,
        buffer_size=60_000,
        learning_starts=320,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=4,
        ent_coef="auto_0.05",
        target_entropy=-3.5,
        policy_kwargs={"net_arch": [256, 256]},
        device=device,
        seed=42,
        verbose=0,
    )
    cb1 = BestDualEvalCallback(
        eval_freq=2500, save_path=BEST_MODEL_OUT, stage_name="S1-Clean",
        best_state=best_state, eval_env=shared_eval_env,
    )
    model.learn(total_timesteps=stage1_steps, callback=cb1, reset_num_timesteps=True)
    env_s1.close()

    # 3. Stage 2: Full Sim-to-Real DR Fine-Tuning
    print(f"\n--- 3. Stage 2: Sim-to-Real DR Fine-Tuning ({stage2_steps} steps) ---", flush=True)
    env_s2 = SubprocVecEnv([make_env(i, use_dr=True, base_seed=40000) for i in range(n_envs)])
    model.set_env(env_s2)
    # Lower learning rate slightly for stable fine-tuning under noisy DR
    for opt in (model.actor.optimizer, model.critic.optimizer):
        for pg in opt.param_groups:
            pg["lr"] = 1.5e-4
    cb2 = BestDualEvalCallback(
        eval_freq=2250, save_path=BEST_MODEL_OUT, stage_name="S2-DR",
        best_state=best_state, eval_env=shared_eval_env,
    )
    model.learn(total_timesteps=stage2_steps, callback=cb2, reset_num_timesteps=False)
    env_s2.close()
    train_elapsed_s = time.perf_counter() - t_train0

    FINAL_MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(FINAL_MODEL_OUT))
    print(
        f"Training done in {train_elapsed_s:.1f}s | Best checkpoint: {best_state['stage']} @{best_state['step']} "
        f"(saved to {BEST_MODEL_OUT})",
        flush=True,
    )

    # 4. Reload BEST saved .zip via SAC.load() and evaluate on Seed 100..129 (clean & stress)
    print("\n--- 4. Reloaded BEST SAC Policy Evaluation (Seed 100..129) ---")
    best_policy = SAC.load(str(BEST_MODEL_OUT), device="cpu")
    rl_clean = evaluate_in_process(best_policy, "clean", "CandC-SAC-Best", env=shared_eval_env)
    rl_stress = evaluate_in_process(best_policy, "stress", "CandC-SAC-Best", env=shared_eval_env)

    total_elapsed_s = time.perf_counter() - t0
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "candidate": "C-Final (S08+S14: 4-Step 6D Skill SAC + Optimal reward.py + 2-Stage Curriculum)",
        "device": device,
        "device_name": dev_name,
        "n_envs": n_envs,
        "stage1_steps": stage1_steps,
        "stage2_steps": stage2_steps,
        "total_timesteps": stage1_steps + stage2_steps,
        "train_elapsed_s": train_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "dev_seeds": DEV_SEEDS,
        "best_checkpoint": {
            "path": str(BEST_MODEL_OUT),
            "stage": best_state["stage"],
            "step": best_state["step"],
            "score": list(best_state["score"]),
        },
        "eval_history": best_state["history"],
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
    print(f"\nTotal elapsed: {total_elapsed_s:.1f}s | Saved: {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
