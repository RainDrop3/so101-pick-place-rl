"""Common Phase 2 evaluation benchmark (Seed 100..129 x Clean / Standard-Stress / Hard-Stress).

NEVER uses final evaluation seeds 0..9.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv

DEV_SEEDS = list(range(100, 130))  # Dev-only validation seeds (NEVER 0..9)

EVAL_MODES: dict[str, Callable[[], DRConfig]] = {
    "clean": DRConfig.clean,
    "stress": DRConfig.stress_eval,
    "hard_stress": DRConfig.hard_stress_eval,
}


def evaluate_policy(
    policy: Any | None,
    mode: str,
    label: str,
    *,
    seeds: list[int] = DEV_SEEDS,
    verbose: bool = True,
    env: PickPlaceSkill6DEnv | None = None,
    predict_fn: Callable[[Any, Any], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Evaluate a policy (or ZeroAction when policy is None) across 30 dev seeds."""
    assert all(s >= 100 for s in seeds), "Seed 0..9 are strictly forbidden in Phase 2!"
    dr = EVAL_MODES[mode]()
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
            elif predict_fn is not None:
                act = predict_fn(policy, obs)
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
        "n_success": len(succ),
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
            f"[{label:24s} | {mode:11s}] "
            f"Succ={summary['success_rate']*100:5.1f}% ({len(succ):2d}/{n}) | "
            f"Margin={summary['margin_mm_mean']:+5.2f}mm (min {summary['margin_mm_min']:+5.2f}) | "
            f"|yaw|={summary['final_abs_ym90_deg_mean']:4.2f}° | "
            f"Time={summary['elapsed_time_s_mean']:4.2f}s | "
            f"Col={summary['abnormal_collision_rate']*100:4.1f}% | "
            f"MonClr={summary['min_monitor_clear_mm_min']:5.1f}mm | "
            f"Rew={summary['total_reward_mean']:+6.2f}",
            flush=True,
        )
    return summary


def evaluate_all_3_levels(
    policy: Any | None,
    label: str,
    *,
    env: PickPlaceSkill6DEnv,
    seeds: list[int] = DEV_SEEDS,
    predict_fn: Callable[[Any, Any], np.ndarray] | None = None,
    verbose: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run Clean, Standard-Stress, and Hard-Stress on Seed 100..129."""
    out: dict[str, dict[str, Any]] = {}
    for mode in ("clean", "stress", "hard_stress"):
        out[mode] = evaluate_policy(
            policy, mode, label, seeds=seeds, verbose=verbose, env=env, predict_fn=predict_fn
        )
    return out


def strip_trials(eval_dict: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        mode: {k: v for k, v in res.items() if k != "trials"}
        for mode, res in eval_dict.items()
    }


class BestDualEvalCallback(BaseCallback):
    """Evaluate periodically on dev seeds 100..129 (clean + standard stress) and save best checkpoint."""

    def __init__(
        self,
        *,
        eval_freq: int,
        save_path: Path,
        stage_name: str,
        best_state: dict[str, Any],
        eval_env: PickPlaceSkill6DEnv,
        eval_seeds: list[int] = DEV_SEEDS,
        predict_fn: Callable[[Any, Any], np.ndarray] | None = None,
    ) -> None:
        super().__init__()
        self.eval_freq = int(eval_freq)
        self.save_path = save_path
        self.stage_name = stage_name
        self.best_state = best_state
        self.eval_env = eval_env
        self.eval_seeds = eval_seeds
        self.predict_fn = predict_fn
        self._next_eval = self.eval_freq

    def _on_training_start(self) -> None:
        # Handle reset_num_timesteps=False cleanly across curriculum stages
        self._next_eval = int(self.num_timesteps) + self.eval_freq

    def _on_step(self) -> bool:
        if self.num_timesteps < self._next_eval:
            return True
        while self._next_eval <= self.num_timesteps:
            self._next_eval += self.eval_freq

        c_res = evaluate_policy(
            self.model,
            "clean",
            f"{self.stage_name}@{self.num_timesteps}",
            seeds=self.eval_seeds,
            verbose=False,
            env=self.eval_env,
            predict_fn=self.predict_fn,
        )
        s_res = evaluate_policy(
            self.model,
            "stress",
            f"{self.stage_name}@{self.num_timesteps}",
            seeds=self.eval_seeds,
            verbose=False,
            env=self.eval_env,
            predict_fn=self.predict_fn,
        )
        # Same composite ranking as Phase 1: combined success first, then combined margin & yaw
        score = (
            round(c_res["success_rate"] + s_res["success_rate"], 4),
            round(
                0.5 * (c_res["margin_mm_mean"] + s_res["margin_mm_mean"])
                - 0.1 * (c_res["final_abs_ym90_deg_mean"] + s_res["final_abs_ym90_deg_mean"]),
                3,
            ),
        )
        improved = score > self.best_state["score"]
        if improved:
            self.best_state["score"] = score
            self.best_state["step"] = int(self.num_timesteps)
            self.best_state["stage"] = self.stage_name
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(str(self.save_path))

        lr_cur = float(self.model.actor.optimizer.param_groups[0]["lr"])
        self.best_state["history"].append({
            "stage": self.stage_name,
            "step": int(self.num_timesteps),
            "lr": lr_cur,
            "clean_succ": c_res["success_rate"],
            "stress_succ": s_res["success_rate"],
            "clean_margin_mm": c_res["margin_mm_mean"],
            "clean_margin_min_mm": c_res["margin_mm_min"],
            "stress_margin_mm": s_res["margin_mm_mean"],
            "stress_margin_min_mm": s_res["margin_mm_min"],
            "clean_yaw_deg": c_res["final_abs_ym90_deg_mean"],
            "stress_yaw_deg": s_res["final_abs_ym90_deg_mean"],
            "saved_best": improved,
        })
        tag = " *NEW BEST*" if improved else ""
        print(
            f"  [EVAL {self.stage_name:8s} @{self.num_timesteps:5d} lr={lr_cur:.1e}] "
            f"Clean={c_res['success_rate']*100:5.1f}% (M={c_res['margin_mm_mean']:+5.2f} [min {c_res['margin_mm_min']:+5.2f}], yaw={c_res['final_abs_ym90_deg_mean']:4.2f}°) | "
            f"Stress={s_res['success_rate']*100:5.1f}% (M={s_res['margin_mm_mean']:+5.2f} [min {s_res['margin_mm_min']:+5.2f}], yaw={s_res['final_abs_ym90_deg_mean']:4.2f}°){tag}",
            flush=True,
        )
        return True
