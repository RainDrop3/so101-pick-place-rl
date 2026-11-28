#!/usr/bin/env python3
"""Phase 2 Final Combined Recipe (CandC-Phase2-Final): 3-Seed Reproducibility Verification.

Combines the proven Phase 2 winners:
  - Axis 1 Winner: SAC + LayerNorm (RLPD Actor/Critic stabilization)
  - Axis 2 Winner: Asymmetric Actor-Critic (Actor: 24D real sensors; Critic: 24D + 9D privileged)
  - Proven baseline reward.py v1 & stable UTD=1, batch=256, 2-stage Clean 5k + Full DR 9k (LR 3e-4 -> 1.5e-4)

Trains independently across 3 training seeds {42, 123, 777}, computes 3-seed mean +/- std on
Seed 100..129 across Clean / Standard-Stress / Hard-Stress, selects the best overall model as
models_rl/cand_c_phase2_best.zip, and verifies strict SAC.load() + 24D actor-only inference.
NEVER uses Seed 0..9.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.utils import ConstantSchedule
from stable_baselines3.common.vec_env import SubprocVecEnv

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv
from phase2.eval_common import (
    DEV_SEEDS,
    BestDualEvalCallback,
    evaluate_all_3_levels,
    strip_trials,
)
from phase2.final_policy import (
    AsymmetricLayerNormSACPolicy,
    predict_actor_only,
    verify_actor_isolation,
)

TRAIN_SEEDS = [42, 123, 777]
MODELS_DIR = REPO_ROOT / "models_rl"
FINAL_BEST_ZIP = MODELS_DIR / "cand_c_phase2_best.zip"
RESULTS_OUT = REPO_ROOT / "results" / "phase2_final_3seed.json"


def make_env(rank: int, *, use_dr: bool, base_seed: int) -> Callable[[], PickPlaceSkill6DEnv]:
    def _init() -> PickPlaceSkill6DEnv:
        return PickPlaceSkill6DEnv(
            dr_config=DRConfig.train_dr() if use_dr else DRConfig.clean(),
            train_seed_offset=base_seed + rank * 1000,
            asymmetric=True,
        )
    return _init


def train_one_seed(
    seed: int,
    shared_eval_env: PickPlaceSkill6DEnv,
    *,
    device: str,
    n_envs: int = 4,
    stage1_steps: int = 5000,
    stage2_steps: int = 9000,
) -> dict[str, Any]:
    print(f"\n=== [CandC-Phase2-Final] Seed {seed} ({stage1_steps} Clean + {stage2_steps} DR) ===", flush=True)
    t0 = time.perf_counter()
    seed_best_zip = MODELS_DIR / f"cand_c_phase2_seed{seed}_best.zip"
    seed_final_zip = MODELS_DIR / f"cand_c_phase2_seed{seed}_final.zip"
    best_state: dict[str, Any] = {"score": (-1.0, -999.0), "step": 0, "stage": "", "history": []}

    # Distinct training env seed offsets per seed (all >= 20000, never near 0..9 or 100..129)
    s1_base = 20000 + seed * 100
    s2_base = 120000 + seed * 100

    env_s1 = SubprocVecEnv([make_env(i, use_dr=False, base_seed=s1_base) for i in range(n_envs)])
    model = SAC(
        AsymmetricLayerNormSACPolicy,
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
        seed=seed,
        verbose=0,
    )
    iso_pre = verify_actor_isolation(model)
    print(f"  [Seed {seed}] Pre-train isolation + LayerNorm test PASS: {iso_pre}", flush=True)

    cb1 = BestDualEvalCallback(
        eval_freq=1500, save_path=seed_best_zip, stage_name="S1-Clean",
        best_state=best_state, eval_env=shared_eval_env,
        predict_fn=predict_actor_only,
    )
    model.learn(total_timesteps=stage1_steps, callback=cb1, reset_num_timesteps=True)
    env_s1.close()

    env_s2 = SubprocVecEnv([make_env(i, use_dr=True, base_seed=s2_base) for i in range(n_envs)])
    model.set_env(env_s2)
    model.lr_schedule = ConstantSchedule(1.5e-4)
    cb2 = BestDualEvalCallback(
        eval_freq=1500, save_path=seed_best_zip, stage_name="S2-DR",
        best_state=best_state, eval_env=shared_eval_env,
        predict_fn=predict_actor_only,
    )
    model.learn(total_timesteps=stage2_steps, callback=cb2, reset_num_timesteps=False)
    env_s2.close()

    train_elapsed_s = time.perf_counter() - t0
    seed_final_zip.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(seed_final_zip))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"  [Seed {seed}] Done in {train_elapsed_s:.1f}s | Best: {best_state['stage']} @{best_state['step']}",
        flush=True,
    )

    reloaded = SAC.load(str(seed_best_zip), device="cpu")
    iso_post = verify_actor_isolation(reloaded)
    evals = evaluate_all_3_levels(
        reloaded,
        f"Phase2-Final-s{seed}",
        env=shared_eval_env,
        predict_fn=predict_actor_only,
    )
    del reloaded
    return {
        "seed": seed,
        "train_elapsed_s": train_elapsed_s,
        "best_zip": str(seed_best_zip),
        "best_checkpoint": {
            "stage": best_state["stage"],
            "step": best_state["step"],
            "score": list(best_state["score"]),
        },
        "actor_isolation_test": iso_post,
        "eval_history": best_state["history"],
        "evaluations": strip_trials(evals),
    }


def aggregate_3seed_stats(per_seed: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    metrics = [
        "success_rate",
        "margin_mm_mean",
        "margin_mm_min",
        "final_abs_ym90_deg_mean",
        "elapsed_time_s_mean",
        "abnormal_collision_rate",
        "monitor_hit_rate",
        "min_monitor_clear_mm_min",
        "total_reward_mean",
    ]
    agg: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("clean", "stress", "hard_stress"):
        agg[mode] = {}
        for m in metrics:
            vals = [float(s["evaluations"][mode][m]) for s in per_seed]
            agg[mode][m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=0)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "values": vals,
            }
    return agg


def overall_rank_key(seed_res: dict[str, Any]) -> tuple[float, float, float]:
    e = seed_res["evaluations"]
    # Rank by Clean + Stress success first, then Hard-Stress success, then 3-level average margin
    s_cs = round(e["clean"]["success_rate"] + e["stress"]["success_rate"], 4)
    s_h = round(e["hard_stress"]["success_rate"], 4)
    m_avg = round(
        (e["clean"]["margin_mm_mean"] + e["stress"]["margin_mm_mean"] + e["hard_stress"]["margin_mm_mean"]) / 3.0,
        3,
    )
    return (s_cs, s_h, m_avg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CandC-Phase2-Final (CPU-only default).")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=TRAIN_SEEDS)
    args = parser.parse_args()

    torch.set_num_threads(max(1, int(args.threads)))
    t_all = time.perf_counter()
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else "CPU"
    print(
        f"=== Phase 2 Final Combined Recipe (CandC-Phase2-Final: Asymmetric LayerNorm SAC) ===\n"
        f"Device: {device} [{dev_name}] | Threads: {args.threads} | n_envs: {args.n_envs} | "
        f"Training Seeds: {args.seeds} | Dev Eval Seeds: 100..129",
        flush=True,
    )

    shared_eval_env = PickPlaceSkill6DEnv(dr_config=DRConfig.clean(), asymmetric=False)

    per_seed = [train_one_seed(s, shared_eval_env, device=device, n_envs=args.n_envs) for s in args.seeds]
    agg = aggregate_3seed_stats(per_seed)

    print("\n=== 3-Seed Reproducibility Summary (Mean +/- Std across seeds {42, 123, 777}) ===", flush=True)
    for mode in ("clean", "stress", "hard_stress"):
        a = agg[mode]
        print(
            f"  [{mode:11s}] "
            f"Succ={a['success_rate']['mean']*100:5.1f}% ± {a['success_rate']['std']*100:4.1f}% | "
            f"Margin={a['margin_mm_mean']['mean']:+5.2f} ± {a['margin_mm_mean']['std']:4.2f}mm "
            f"(min {a['margin_mm_min']['mean']:+5.2f} ± {a['margin_mm_min']['std']:4.2f}) | "
            f"|yaw|={a['final_abs_ym90_deg_mean']['mean']:4.2f} ± {a['final_abs_ym90_deg_mean']['std']:4.2f}° | "
            f"Time={a['elapsed_time_s_mean']['mean']:4.2f}s | "
            f"Col={a['abnormal_collision_rate']['mean']*100:4.1f}% | "
            f"MonClr={a['min_monitor_clear_mm_min']['mean']:5.1f}mm",
            flush=True,
        )

    winner = max(per_seed, key=overall_rank_key)
    FINAL_BEST_ZIP.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(winner["best_zip"], FINAL_BEST_ZIP)
    print(f"\nSelected overall best seed={winner['seed']} -> copied to {FINAL_BEST_ZIP}", flush=True)

    # Final strict reload verification of models_rl/cand_c_phase2_best.zip
    best_model = SAC.load(str(FINAL_BEST_ZIP), device="cpu")
    best_iso = verify_actor_isolation(best_model)
    print(f"Reloaded {FINAL_BEST_ZIP.name} 24D isolation + LN verification PASS: {best_iso}", flush=True)
    best_evals = evaluate_all_3_levels(
        best_model,
        "CandC-Phase2-Final-Best",
        env=shared_eval_env,
        predict_fn=predict_actor_only,
    )

    out = {
        "recipe": "CandC-Phase2-Final (Asymmetric LayerNorm SAC: 24D Actor / 33D Privileged Critic + Post-Linear LayerNorm + reward.py v1 + 2-Stage Clean 5k / DR 9k)",
        "adopted_axes": {
            "axis1_algo": "ADOPTED SAC+LayerNorm (rejected TD3)",
            "axis2_asym": "ADOPTED Asymmetric Critic (24D Actor / 33D Critic)",
            "axis3_sched": "REJECTED UTD=2/batch=512 (kept UTD=1, batch=256, 5k Clean + 9k DR)",
            "axis4_barrier": "REJECTED reward_v2 nonlinear barrier (kept O(1) reward.py v1)",
        },
        "device": device,
        "device_name": dev_name,
        "train_seeds": TRAIN_SEEDS,
        "dev_seeds": DEV_SEEDS,
        "total_elapsed_s": time.perf_counter() - t_all,
        "per_seed_results": per_seed,
        "three_seed_summary": agg,
        "best_model": {
            "path": str(FINAL_BEST_ZIP),
            "winner_seed": winner["seed"],
            "winner_checkpoint": winner["best_checkpoint"],
            "actor_isolation_test": best_iso,
            "evaluations": strip_trials(best_evals),
        },
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nPhase 2 Final 3-Seed Verification complete in {out['total_elapsed_s']:.1f}s | Saved: {RESULTS_OUT}", flush=True)


if __name__ == "__main__":
    main()
