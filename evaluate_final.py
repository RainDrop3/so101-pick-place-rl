#!/usr/bin/env python3
"""Final Evaluation Entrypoint for CandC-Phase2-Final (Asymmetric LayerNorm SAC).

Strictly reloads models_rl/cand_c_phase2_best.zip via SAC.load(), verifies 24D real-world
Actor isolation (zero privileged state access), and evaluates on PickPlaceSkill6DEnv.

Examples:
  # Dev validation (Seed 100..129, Clean + Standard-Stress + Hard-Stress):
  python evaluate_final.py --mode all

  # Quick single-seed smoke check (Seed 100, Clean):
  python evaluate_final.py --mode clean --seeds 100

  # Official final sealed benchmark (Seed 0..9, Clean, nominal DR OFF):
  python evaluate_final.py --official
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stable_baselines3 import SAC

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv
from phase2.eval_common import DEV_SEEDS, EVAL_MODES, evaluate_policy, strip_trials
from phase2.final_policy import predict_actor_only, verify_actor_isolation

DEFAULT_MODEL = REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CandC-Phase2-Final 6-DOF Pick-and-Place policy.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to saved SAC .zip model.")
    parser.add_argument(
        "--mode",
        choices=["clean", "stress", "hard_stress", "all"],
        default="all",
        help="Evaluation stress level (default: all).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of evaluation seeds (default: dev seeds 100..129).",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Run official nominal evaluation on sealed Seed 0..9 (Clean DR OFF).",
    )
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save JSON summary.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = args.model.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    print(f"Loading policy via SAC.load(): {model_path}", flush=True)
    policy = SAC.load(str(model_path), device="cpu")
    iso = verify_actor_isolation(policy)
    print(f"24D real-world Actor isolation & LayerNorm check PASS: {iso}", flush=True)

    env = PickPlaceSkill6DEnv(dr_config=DRConfig.clean(), asymmetric=False)

    if args.official:
        seeds = list(range(0, 10))
        modes = ["clean"]
        print("\n=== OFFICIAL FINAL EVALUATION (Seed 0..9, Clean / DR OFF) ===", flush=True)
        # Run directly (evaluate_policy enforces s>=100 for dev benchmark)
        trials = []
        env.dr = DRConfig.clean()
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            done = False
            total_rew = 0.0
            info = {}
            while not done:
                act = predict_actor_only(policy, obs)
                obs, rew, term, trunc, info = env.step(act)
                total_rew += float(rew)
                done = bool(term or trunc)
            info["seed"] = seed
            info["total_reward"] = total_rew
            trials.append(info)
            status = "PASS" if info["is_success"] else "FAIL"
            print(
                f"  Seed {seed:2d}: {status} | Margin={info['margin_mm']:+5.2f}mm | "
                f"|yaw|={info['final_abs_ym90_deg']:4.2f}° | Time={info['elapsed_time_s']:4.2f}s | "
                f"Col={info['abnormal_collision']} | MonClr={info['min_monitor_clear_mm']:5.1f}mm",
                flush=True,
            )
        n_succ = sum(t["is_success"] for t in trials)
        margins = [t["margin_mm"] for t in trials if t["margin_mm"] > -50.0]
        yaws = [t["final_abs_ym90_deg"] for t in trials if t["margin_mm"] > -50.0]
        times = [t["elapsed_time_s"] for t in trials if t["is_success"]]
        mon_min = min(t["min_monitor_clear_mm"] for t in trials)
        print(
            f"\n[OFFICIAL Seed 0..9] Success={n_succ}/10 ({n_succ*10:.1f}%) | "
            f"Margin={sum(margins)/len(margins):+.2f}mm (min {min(margins):+.2f}) | "
            f"|yaw|={sum(yaws)/len(yaws):.2f}° | Time={sum(times)/len(times):.2f}s | "
            f"Col={sum(t['abnormal_collision'] for t in trials)}/10 | MonClr={mon_min:.1f}mm",
            flush=True,
        )
        if args.save_json:
            args.save_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_json.write_text(
                json.dumps({"model": str(model_path), "isolation": iso, "trials": trials}, indent=2),
                encoding="utf-8",
            )
        return

    seeds = args.seeds if args.seeds is not None else DEV_SEEDS
    modes = list(EVAL_MODES.keys()) if args.mode == "all" else [args.mode]
    results = {}
    for m in modes:
        results[m] = evaluate_policy(
            policy, m, "CandC-Phase2-Final-Best", seeds=seeds, env=env, predict_fn=predict_actor_only
        )
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_json.write_text(
            json.dumps(
                {"model": str(model_path), "isolation": iso, "evaluations": strip_trials(results)},
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
