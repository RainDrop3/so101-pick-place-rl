"""Pure SAC training script for pure_rl (10 Hz, 6-DOF pick-and-place, NO demonstrations / BC).

    python -m pure_rl.train --config pure_rl/config.yaml --run-name A_mix \
        [--device auto|cpu|cuda] [--steps N] [--n-envs N] [--reset-mix on|off] \
        [--eval-freq N] [--resume RUN_DIR] [--seed N]

Outputs go to ``outputs/pure_rl/<run_name>/``::

    run_config.yaml        effective config (+ CLI overrides, config_hash, git commit) under ``run_meta``
    reward_used.py         copy of pure_rl/reward.py at launch time
    tensorboard/           SB3 + curriculum/eval/train/reward scalars
    checkpoints/           model_<steps>.zip (latest 2), replay_buffer.pkl, curriculum_state.json
    evals/history.csv      one row per dev evaluation
    best_model.zip         best dev-eval score (weights only, no replay buffer)
    final_model.zip        model at the end of training
    isolation_check.json   actor-isolation / LayerNorm check of the selected model

Callbacks: reset-mix + DR-stage curriculum, dev evaluation (seeds >= 100 only, seeds 0..9 are sealed),
training episode statistics, periodic checkpointing (resumable with --resume).
"""

from __future__ import annotations

import os

# Must be set before numpy / torch / mujoco are imported (also inherited by env worker processes).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import copy
import csv
import functools
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch as th
import yaml
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv, VecMonitor

from pure_rl.config import REPO_ROOT, config_hash, load_config, resolve_repo_path, seed_range
from pure_rl.env import PickPlace10HzEnv
from pure_rl.policy import (
    AsymmetricLayerNormSACPolicy,
    load_policy_cpu,
    predict_actor_only,
    verify_actor_isolation,
)

DEFAULT_OUT_ROOT = "outputs/pure_rl"
MIN_DEV_SEED = 100  # seeds 0..9 are sealed for the official evaluation; dev seeds must never overlap
EVAL_METRIC_KEYS = ("success", "success_rule", "collision", "margin_mm", "yaw_deg", "rms_da", "max_stage")
MODEL_CKPT_RE = re.compile(r"^model_(\d+)\.zip$")


# --------------------------------------------------------------------------------------
# Pure helpers (unit-tested without launching training)
# --------------------------------------------------------------------------------------
def check_dev_seeds(seeds: Sequence[int], official_pair: Optional[Sequence[int]] = None) -> list[int]:
    """Fail loudly if the dev-eval seeds could touch the sealed official seeds (0..9)."""
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise AssertionError("dev eval seed list is empty")
    if min(seeds) < MIN_DEV_SEED:
        raise AssertionError(
            f"dev eval seeds must be >= {MIN_DEV_SEED} (seeds 0..9 are sealed for the official "
            f"evaluation); got min(seeds)={min(seeds)}"
        )
    if official_pair is not None:
        official = set(seed_range(list(official_pair)))
        overlap = sorted(official & set(seeds))
        if overlap:
            raise AssertionError(f"dev eval seeds overlap the official seeds: {overlap}")
    return seeds


def reset_mix_at(cfg: dict[str, Any], step: int, total: int) -> Optional[dict[str, float]]:
    """Start-state mixture at a global step. None means 100% 'ready' (the env default)."""
    rm = cfg["curriculum"]["reset_mix"]
    if not rm.get("enabled", True):
        return None
    init = {k: float(v) for k, v in rm["initial"].items()}
    norm = sum(init.values())
    init = {k: v / norm for k, v in init.items()}
    hold = float(rm["hold_frac"]) * total
    end = float(rm["anneal_end_frac"]) * total
    if step < hold:
        return init
    if step >= end:
        return None
    f = (step - hold) / (end - hold)
    out = {k: (1.0 - f) * v for k, v in init.items() if k != "ready"}
    out["ready"] = (1.0 - f) * init.get("ready", 0.0) + f
    return out


def p_ready_of(mix: Optional[dict[str, float]]) -> float:
    return 1.0 if mix is None else float(mix.get("ready", 0.0))


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if len(xs) else 0.0


def summarize_eval_episodes(eps: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Per-mode dev-eval metrics from per-episode records (margin/yaw averaged over successes only)."""
    succ = [e for e in eps if e["success"]]
    return {
        "n": float(len(eps)),
        "success": _mean([float(e["success"]) for e in eps]),
        "success_rule": _mean([float(e["success_rule"]) for e in eps]),
        "collision": _mean([float(e["collision"]) for e in eps]),
        "margin_mm": _mean([e["margin_mm"] for e in succ]),
        "yaw_deg": _mean([e["yaw_deg"] for e in succ]),
        "rms_da": _mean([e["rms_da"] for e in eps]),
        "max_stage": _mean([float(e["max_stage"]) for e in eps]),
    }


def eval_score(results: dict[str, dict[str, float]], modes: Sequence[str]) -> tuple[float, float, float]:
    """Lexicographic checkpoint score (design doc 4.1 (3)); sums over the eval modes (clean + std_stress)."""
    rs = [results[m] for m in modes]
    succ = sum(r["success"] for r in rs)
    col = sum(r["collision"] for r in rs)
    margin = sum(r["margin_mm"] for r in rs)
    yaw = sum(r["yaw_deg"] for r in rs)
    rms = sum(r["rms_da"] for r in rs)
    return (
        round(succ - 2.0 * col, 4) + 0.0,
        round(-col, 4) + 0.0,
        round(0.5 * margin - 0.1 * yaw - 2.0 * rms, 3) + 0.0,
    )


def aggregate_episode_stats(stats: Sequence[dict[str, Any]], success_key: str) -> dict[str, float]:
    """Tensorboard scalars for a window of finished training episodes (from info['episode_stats'])."""
    out: dict[str, float] = {}
    if not stats:
        return out
    succ = np.array([bool(s.get(success_key, False)) for s in stats], dtype=np.float64)
    stage = np.array([int(s["max_stage"]) for s in stats], dtype=np.float64)
    out["train/success"] = float(succ.mean())
    for kind in sorted({str(s["start_kind"]) for s in stats}):
        sel = np.array([str(s["start_kind"]) == kind for s in stats])
        out[f"train/success_{kind}"] = float(succ[sel].mean())
    out["train/max_stage_mean"] = float(stage.mean())
    for k in range(1, 6):
        out[f"train/stage_ge_{k}"] = float((stage >= k).mean())
    terms = sorted({t for s in stats for t in s.get("reward_terms_sum", {})})
    for t in terms:
        out[f"reward/{t}"] = _mean([float(s.get("reward_terms_sum", {}).get(t, 0.0)) for s in stats])
    out["train/shield_hard_rate"] = _mean([float(s["shield_hard_rate"]) for s in stats])
    out["train/collision_rate"] = _mean([float(bool(s["any_collision"])) for s in stats])
    out["train/oob_rate"] = _mean([float(s.get("termination_reason") == "out_of_workspace") for s in stats])
    out["train/ep_len"] = _mean([float(s["steps"]) for s in stats])
    out["train/return"] = _mean([float(s["return"]) for s in stats])
    return out


# --------------------------------------------------------------------------------------
# Curriculum
# --------------------------------------------------------------------------------------
@dataclass
class CurriculumState:
    """Everything the curriculum needs to survive a --resume."""

    dr_stage: int = 0
    dr_stage_start_step: int = 0
    best_score: Optional[list] = None
    latest_clean_success: Optional[float] = None
    latest_eval_step: int = -1

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: Path) -> "CurriculumState":
        data = json.loads(path.read_text(encoding="utf-8"))
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class CurriculumCallback(BaseCallback):
    """Reset-mix annealing + DR stage progression; pushes changes to the vec env via env_method."""

    def __init__(
        self,
        cfg: dict[str, Any],
        state: CurriculumState,
        state_path: Path,
        total_timesteps: int,
        check_every: int = 1000,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        cur = cfg["curriculum"]
        self.cfg = cfg
        self.state = state
        self.state_path = state_path
        self.total = int(total_timesteps)
        self.check_every = int(check_every)
        self.dr_stages: list[str] = list(cur["dr_stages"])
        self.gate = float(cur["dr_gate_success"])
        self.dwell = int(cur["dr_min_dwell_steps"])
        self._last_check = -(10**18)
        self._pushed_p: Optional[float] = None
        self._pushed_none = False
        self._cur_p_ready = 1.0

    # ---- accessors
    @property
    def dr_name(self) -> str:
        return self.dr_stages[self.state.dr_stage]

    def save_state(self) -> None:
        self.state.save(self.state_path)

    # ---- env pushes
    def _push_dr(self) -> None:
        self.training_env.env_method("set_dr", self.dr_name)

    def _sync_mix(self, step: int, force: bool = False) -> None:
        mix = reset_mix_at(self.cfg, step, self.total)
        self._cur_p_ready = p_ready_of(mix)
        if mix is None:
            if force or not self._pushed_none:
                self.training_env.env_method("set_reset_mix", None)
                self._pushed_none, self._pushed_p = True, 1.0
            return
        if force or self._pushed_none or self._pushed_p is None or abs(self._cur_p_ready - self._pushed_p) >= 0.02:
            self.training_env.env_method("set_reset_mix", mix)
            self._pushed_none, self._pushed_p = False, self._cur_p_ready

    def _record(self) -> None:
        self.logger.record("curriculum/p_ready", self._cur_p_ready)
        self.logger.record("curriculum/dr_stage", self.state.dr_stage)

    # ---- DR stage gate
    def _maybe_advance(self, step: int) -> None:
        st = self.state
        if st.dr_stage >= len(self.dr_stages) - 1 or st.latest_clean_success is None:
            return
        if st.latest_clean_success < self.gate or step - st.dr_stage_start_step < self.dwell:
            return
        old = self.dr_name
        st.dr_stage += 1
        st.dr_stage_start_step = int(step)
        st.latest_clean_success = None  # require a fresh eval taken under the new stage
        self._push_dr()
        self.save_state()
        print(f"[curriculum] DR stage {old} -> {self.dr_name} at step {step}", flush=True)

    def on_eval(self, step: int, clean_success: float) -> None:
        """Called by DevEvalCallback with the latest clean dev success."""
        self.state.latest_clean_success = float(clean_success)
        self.state.latest_eval_step = int(step)
        self._maybe_advance(step)
        self._record()

    # ---- SB3 hooks
    def _on_training_start(self) -> None:
        self._push_dr()
        self._sync_mix(self.num_timesteps, force=True)
        self._record()
        print(
            f"[curriculum] start: dr={self.dr_name} (stage {self.state.dr_stage}), "
            f"p_ready={self._cur_p_ready:.2f}",
            flush=True,
        )

    def _on_step(self) -> bool:
        ts = self.num_timesteps
        if ts - self._last_check < self.check_every:
            return True
        self._last_check = ts
        self._sync_mix(ts)
        self._maybe_advance(ts)
        self._record()
        return True


# --------------------------------------------------------------------------------------
# Training-episode statistics
# --------------------------------------------------------------------------------------
class EpisodeStatsCallback(BaseCallback):
    def __init__(self, success_key: str, every_episodes: int, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.success_key = success_key
        self.every = max(1, int(every_episodes))
        self._buf: list[dict[str, Any]] = []
        self.total_episodes = 0

    def _flush(self) -> None:
        for key, val in aggregate_episode_stats(self._buf, self.success_key).items():
            self.logger.record(key, val)
        self.logger.record("train/episodes_total", self.total_episodes)
        self._buf = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", ()):
            st = info.get("episode_stats")
            if st is None:
                continue
            self._buf.append(st)
            self.total_episodes += 1
            if len(self._buf) >= self.every:
                self._flush()
        return True


# --------------------------------------------------------------------------------------
# Dev evaluation
# --------------------------------------------------------------------------------------
def run_dev_eval(
    model: Any, env: PickPlace10HzEnv, modes: Sequence[str], seeds: Sequence[int]
) -> dict[str, dict[str, float]]:
    """Deterministic actor-only rollouts on one in-process env; always starts from 'ready' (no reset mix)."""
    check_dev_seeds(seeds)
    key = env.success_key
    env.set_reset_mix(None)
    results: dict[str, dict[str, float]] = {}
    for mode in modes:
        env.set_dr(mode)
        eps: list[dict[str, Any]] = []
        for seed in seeds:
            obs, _ = env.reset(seed=int(seed), options={"start": "ready"})
            done, info = False, {}
            while not done:
                action = predict_actor_only(model, obs["actor"])
                obs, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
            st = info["episode_stats"]
            eps.append(
                {
                    "success": bool(info[key]),
                    "success_rule": bool(info["is_success_rule"]),
                    "collision": bool(st["any_collision"]),
                    "margin_mm": float(st["margin_mm"]),
                    "yaw_deg": float(st["final_abs_yaw90_deg"]),
                    "rms_da": float(st["rms_da"]),
                    "max_stage": int(st["max_stage"]),
                }
            )
        results[mode] = summarize_eval_episodes(eps)
    return results


class DevEvalCallback(BaseCallback):
    """Dev evaluation every ``eval_freq`` env steps; keeps best_model.zip, evals/history.csv, TB scalars."""

    def __init__(
        self,
        cfg: dict[str, Any],
        run_dir: Path,
        curriculum: CurriculumCallback,
        eval_freq: int,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        ev = cfg["eval"]
        self.cfg = cfg
        self.run_dir = run_dir
        self.curriculum = curriculum
        self.eval_freq = int(eval_freq)
        self.seeds = check_dev_seeds(seed_range(ev["dev_seeds"]), ev.get("official_seeds"))
        self.modes: list[str] = list(ev["train_eval_modes"])
        self.gate_mode = "clean" if "clean" in self.modes else self.modes[0]
        self.env: Optional[PickPlace10HzEnv] = None
        self._last_eval = 0
        self.history_path = run_dir / "evals" / "history.csv"
        self.fieldnames = (
            ["timesteps", "wall_s", "eval_s", "dr_stage", "p_ready", "score1", "score2", "score3", "is_best"]
            + [f"{m}_{k}" for m in self.modes for k in EVAL_METRIC_KEYS]
        )
        self._t0 = time.time()

    def _on_training_start(self) -> None:
        self.env = PickPlace10HzEnv(self.cfg, dr=self.gate_mode)
        self._last_eval = (self.num_timesteps // self.eval_freq) * self.eval_freq
        self._t0 = time.time()

    def _on_training_end(self) -> None:
        if self.env is not None:
            self.env.close()
            self.env = None

    def _append_history(self, row: dict[str, Any]) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.history_path.exists() or self.history_path.stat().st_size == 0
        with open(self.history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames, extrasaction="ignore")
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    def evaluate(self, step: int) -> dict[str, Any]:
        assert self.env is not None
        t0 = time.time()
        results = run_dev_eval(self.model, self.env, self.modes, self.seeds)
        self.model.policy.set_training_mode(True)
        eval_s = time.time() - t0

        score = eval_score(results, self.modes)
        st = self.curriculum.state
        best = tuple(st.best_score) if st.best_score is not None else None
        is_best = best is None or score > best
        if is_best:
            st.best_score = list(score)
            self.model.save(self.run_dir / "best_model.zip")

        row: dict[str, Any] = {
            "timesteps": step,
            "wall_s": round(time.time() - self._t0, 1),
            "eval_s": round(eval_s, 1),
            "dr_stage": self.curriculum.dr_name,
            "p_ready": round(self.curriculum._cur_p_ready, 4),
            "score1": score[0],
            "score2": score[1],
            "score3": score[2],
            "is_best": int(is_best),
        }
        for mode, res in results.items():
            for key in EVAL_METRIC_KEYS:
                row[f"{mode}_{key}"] = round(res[key], 5)
                self.logger.record(f"eval/{mode}_{key}", res[key])
        for i, val in enumerate(score, start=1):
            self.logger.record(f"eval/score{i}", val)
        self.logger.record("eval/is_best", int(is_best))
        self.logger.record("eval/seconds", eval_s)
        self._append_history(row)

        self.curriculum.on_eval(step, results[self.gate_mode]["success"])  # may advance the DR stage
        self.curriculum.save_state()
        self.logger.dump(step)

        print(
            f"[eval] step={step} score={score} best={'YES' if is_best else 'no'} "
            + " ".join(f"{m}: succ={r['success']:.2f} col={r['collision']:.2f}" for m, r in results.items())
            + f" ({eval_s:.0f}s)",
            flush=True,
        )
        return row

    def _on_step(self) -> bool:
        ts = self.num_timesteps
        if ts - self._last_eval < self.eval_freq:
            return True
        self._last_eval = (ts // self.eval_freq) * self.eval_freq
        self.evaluate(ts)
        return True


# --------------------------------------------------------------------------------------
# Checkpointing
# --------------------------------------------------------------------------------------
def list_model_checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    found = []
    for p in ckpt_dir.glob("model_*.zip"):
        m = MODEL_CKPT_RE.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    return sorted(found)


class CheckpointCallback(BaseCallback):
    def __init__(self, run_dir: Path, curriculum: CurriculumCallback, freq: int, keep: int = 2, verbose: int = 0):
        super().__init__(verbose)
        self.dir = run_dir / "checkpoints"
        self.curriculum = curriculum
        self.freq = int(freq)
        self.keep = int(keep)
        self._last = 0
        self._last_saved_step = -1

    def save(self) -> None:
        step = int(self.model.num_timesteps)
        if step == self._last_saved_step:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self.model.save(self.dir / f"model_{step}.zip")
        tmp = self.dir / "replay_buffer.tmp.pkl"
        self.model.save_replay_buffer(tmp)
        os.replace(tmp, self.dir / "replay_buffer.pkl")
        self.curriculum.save_state()
        self._last_saved_step = step
        for _, old in list_model_checkpoints(self.dir)[: -self.keep]:
            old.unlink(missing_ok=True)
        print(f"[checkpoint] step={step} saved ({time.time() - t0:.1f}s)", flush=True)

    def _on_training_start(self) -> None:
        self._last = (self.num_timesteps // self.freq) * self.freq

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.freq:
            self._last = (self.num_timesteps // self.freq) * self.freq
            self.save()
        return True

    def _on_training_end(self) -> None:
        self.save()


# --------------------------------------------------------------------------------------
# Setup helpers
# --------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m pure_rl.train", description="Pure SAC training for pure_rl (no demonstrations)."
    )
    p.add_argument("--config", default="pure_rl/config.yaml", help="config yaml (default: pure_rl/config.yaml)")
    p.add_argument("--run-name", help="output dir name under outputs/pure_rl/ (required unless --resume)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], help="override training.device")
    p.add_argument("--steps", type=int, help="override training.total_timesteps")
    p.add_argument("--n-envs", type=int, help="override training.n_envs")
    p.add_argument("--reset-mix", choices=["on", "off"], help="override curriculum.reset_mix.enabled")
    p.add_argument("--eval-freq", type=int, help="override training.eval_freq (env steps)")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a previous run from its latest checkpoint")
    p.add_argument("--seed", type=int, help="override training.seed")
    # Hidden options (tests / debugging)
    p.add_argument("--out-root", help=argparse.SUPPRESS)
    p.add_argument("--dev-seeds", type=int, nargs=2, metavar=("LO", "HI"), help=argparse.SUPPRESS)
    p.add_argument("--learning-starts", type=int, help=argparse.SUPPRESS)
    p.add_argument("--checkpoint-freq", type=int, help=argparse.SUPPRESS)
    p.add_argument("--buffer-size", type=int, help=argparse.SUPPRESS)
    p.add_argument("--batch-size", type=int, help=argparse.SUPPRESS)
    return p


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Apply CLI overrides in place; returns {dotted.key: value} of what was overridden."""
    applied: dict[str, Any] = {}

    def put(section: str, key: str, value: Any, sub: Optional[str] = None) -> None:
        target = cfg[section] if sub is None else cfg[section][sub]
        target[key] = value
        applied[f"{section}.{key}" if sub is None else f"{section}.{sub}.{key}"] = value

    for arg, key in (
        ("device", "device"),
        ("steps", "total_timesteps"),
        ("n_envs", "n_envs"),
        ("eval_freq", "eval_freq"),
        ("seed", "seed"),
        ("learning_starts", "learning_starts"),
        ("checkpoint_freq", "checkpoint_freq"),
        ("buffer_size", "buffer_size"),
        ("batch_size", "batch_size"),
    ):
        val = getattr(args, arg, None)
        if val is not None:
            put("training", key, val)
    if getattr(args, "reset_mix", None) is not None:
        put("curriculum", "enabled", args.reset_mix == "on", sub="reset_mix")
    if getattr(args, "dev_seeds", None) is not None:
        put("eval", "dev_seeds", [int(args.dev_seeds[0]), int(args.dev_seeds[1])])
    return applied


def _git_info() -> dict[str, Any]:
    def run(*a: str) -> str:
        try:
            r = subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, timeout=15)
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""

    commit = run("rev-parse", "HEAD")
    return {"git_commit": commit or None, "git_dirty": bool(run("status", "--porcelain")) if commit else None}


def _lib_versions() -> dict[str, str]:
    import gymnasium
    import mujoco
    import stable_baselines3

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(th.__version__),
        "stable_baselines3": str(stable_baselines3.__version__),
        "gymnasium": str(gymnasium.__version__),
        "mujoco": str(mujoco.__version__),
        "numpy": str(np.__version__),
    }


def write_run_config(path: Path, cfg: dict[str, Any], meta: dict[str, Any]) -> None:
    doc = copy.deepcopy(cfg)
    doc["run_meta"] = meta
    path.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True), encoding="utf-8")


def make_vec_env(cfg: dict[str, Any], n_envs: int, dr: str, mix: Optional[dict[str, float]]) -> VecEnv:
    """DummyVecEnv for one env, SubprocVecEnv otherwise. Factories are picklable (partial over the class)."""
    fns = [functools.partial(PickPlace10HzEnv, cfg, dr=dr, reset_mix=mix) for _ in range(n_envs)]
    if n_envs == 1:
        vec: VecEnv = DummyVecEnv(fns)
    else:
        start_method = "spawn" if sys.platform == "win32" else None  # None: forkserver on Linux
        vec = SubprocVecEnv(fns, start_method=start_method)
    return VecMonitor(vec)


def build_model(cfg: dict[str, Any], vec_env: VecEnv, tb_dir: Path) -> SAC:
    tr = cfg["training"]
    target_entropy = tr["target_entropy"]
    target_entropy = target_entropy if isinstance(target_entropy, str) else float(target_entropy)
    return SAC(
        AsymmetricLayerNormSACPolicy,
        vec_env,
        learning_rate=float(tr["learning_rate"]),
        buffer_size=int(tr["buffer_size"]),
        learning_starts=int(tr["learning_starts"]),
        batch_size=int(tr["batch_size"]),
        tau=float(tr["tau"]),
        gamma=float(tr["gamma"]),
        train_freq=int(tr["train_freq"]),
        gradient_steps=int(tr["gradient_steps"]),
        ent_coef=tr["ent_coef"],
        target_entropy=target_entropy,
        policy_kwargs={"net_arch": list(tr["net_arch"]), "n_critics": int(tr["n_critics"])},
        tensorboard_log=str(tb_dir),
        device=tr["device"],
        seed=int(tr["seed"]),
        verbose=1,
    )


def resolve_existing(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p.resolve()
    return resolve_repo_path(p)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    t_launch = time.time()

    resume = args.resume is not None
    if resume:
        run_dir = resolve_existing(args.resume)
        if not (run_dir / "run_config.yaml").is_file():
            parser.error(f"--resume: {run_dir} has no run_config.yaml")
        cfg = load_config(run_dir / "run_config.yaml")
        meta: dict[str, Any] = cfg.pop("run_meta", {}) or {}
        run_name = str(meta.get("run_name", run_dir.name))
        old_n_envs = int(cfg["training"]["n_envs"])
        if args.n_envs is not None and int(args.n_envs) != old_n_envs:
            parser.error(f"--resume: n_envs cannot change (run used {old_n_envs}; replay buffer layout depends on it)")
    else:
        if not args.run_name:
            parser.error("--run-name is required (unless --resume)")
        run_name = args.run_name
        cfg_path = resolve_existing(args.config)
        cfg = load_config(cfg_path)
        out_root = resolve_existing(args.out_root) if args.out_root else resolve_repo_path(DEFAULT_OUT_ROOT)
        run_dir = out_root / run_name
        if run_dir.exists() and any(run_dir.iterdir()):
            parser.error(f"run dir already exists and is not empty: {run_dir} (use --resume or another --run-name)")
        meta = {"source_config": str(cfg_path)}

    overrides = apply_cli_overrides(cfg, args)
    tr = cfg["training"]
    assert abs(float(cfg["reward"]["gamma"]) - float(tr["gamma"])) < 1e-12, "reward.gamma must equal training.gamma"
    check_dev_seeds(seed_range(cfg["eval"]["dev_seeds"]), cfg["eval"].get("official_seeds"))
    if tr["device"] == "cuda" and not th.cuda.is_available():
        parser.error("--device cuda requested but CUDA is not available")

    total = int(tr["total_timesteps"])
    n_envs = int(tr["n_envs"])
    success_key = str(cfg["judge"].get("success_key", "is_success"))
    th.set_num_threads(int(tr["torch_threads"]))

    # ---- run directory / provenance
    for sub in ("checkpoints", "evals", "tensorboard"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    meta.update(
        {
            "run_name": run_name,
            "config_hash": config_hash(cfg),
            "cli_overrides": {**meta.get("cli_overrides", {}), **overrides} if resume else overrides,
            "versions": _lib_versions(),
            **({"created_at": datetime.now().isoformat(timespec="seconds"), **_git_info()} if not resume else {}),
        }
    )
    if resume:
        meta.setdefault("resumes", []).append(
            {"at": datetime.now().isoformat(timespec="seconds"), "overrides": overrides, **_git_info()}
        )
    write_run_config(run_dir / "run_config.yaml", cfg, meta)
    if not resume or not (run_dir / "reward_used.py").exists():
        shutil.copy2(REPO_ROOT / "pure_rl" / "reward.py", run_dir / "reward_used.py")

    ckpt_dir = run_dir / "checkpoints"
    state_path = ckpt_dir / "curriculum_state.json"
    tb_dir = run_dir / "tensorboard"

    # ---- model / env
    state = CurriculumState()
    start_step = 0
    ckpt: Optional[Path] = None
    if resume:
        ckpts = list_model_checkpoints(ckpt_dir)
        if not ckpts:
            parser.error(f"--resume: no model_<steps>.zip in {ckpt_dir}")
        start_step, ckpt = ckpts[-1]
        if state_path.exists():
            state = CurriculumState.load(state_path)

    vec_env = make_vec_env(cfg, n_envs, dr=cfg["curriculum"]["dr_stages"][state.dr_stage],
                           mix=reset_mix_at(cfg, start_step, total))
    interrupted = False
    try:
        if resume:
            assert ckpt is not None
            model = SAC.load(
                str(ckpt),
                env=vec_env,
                device=tr["device"],
                custom_objects={"policy_class": AsymmetricLayerNormSACPolicy},
                tensorboard_log=str(tb_dir),
            )
            rb_path = ckpt_dir / "replay_buffer.pkl"
            if rb_path.exists():
                model.load_replay_buffer(rb_path)
            else:
                print("[resume] WARNING: replay_buffer.pkl missing, continuing with an EMPTY buffer", flush=True)
            # Fresh env/torch seeds for the continued run (otherwise the same cube spawns would replay).
            model.set_random_seed(int(tr["seed"]) + int(model.num_timesteps))
            print(f"[resume] {ckpt.name}: num_timesteps={model.num_timesteps}, buffer={model.replay_buffer.size()}",
                  flush=True)
        else:
            vec_env.seed(int(tr["seed"]))  # env rank i gets training.seed + i at its first reset
            model = build_model(cfg, vec_env, tb_dir)
        print(f"[train] run={run_name} device={model.device} n_envs={n_envs} total={total} "
              f"config_hash={meta['config_hash']}", flush=True)

        curriculum = CurriculumCallback(cfg, state, state_path, total)
        stats_cb = EpisodeStatsCallback(success_key, int(tr["stats_every_episodes"]))
        eval_cb = DevEvalCallback(cfg, run_dir, curriculum, int(tr["eval_freq"]))
        ckpt_cb = CheckpointCallback(run_dir, curriculum, int(tr["checkpoint_freq"]))
        callbacks = CallbackList([curriculum, stats_cb, eval_cb, ckpt_cb])

        remaining = total - int(model.num_timesteps)
        if remaining > 0:
            try:
                model.learn(
                    total_timesteps=remaining,
                    callback=callbacks,
                    tb_log_name="sac",
                    reset_num_timesteps=False,
                )
            except KeyboardInterrupt:
                interrupted = True
                print("\n[train] interrupted: saving a resumable checkpoint", flush=True)
                ckpt_cb.model = model
                ckpt_cb.save()
        else:
            print(f"[train] nothing to do: num_timesteps {model.num_timesteps} >= total {total}", flush=True)

        # ---- finish
        model.save(run_dir / "final_model.zip")
        best_path = run_dir / "best_model.zip"
        selected = best_path if best_path.exists() else run_dir / "final_model.zip"
        iso: dict[str, Any] = {"checked_model": selected.name}
        try:
            iso.update(verify_actor_isolation(load_policy_cpu(selected), 64))
            iso["passed"] = True
        except AssertionError as exc:
            iso.update({"passed": False, "error": str(exc)})
        (run_dir / "isolation_check.json").write_text(json.dumps(iso, indent=2), encoding="utf-8")

        wall = time.time() - t_launch
        history = run_dir / "evals" / "history.csv"
        print("\n=== pure_rl training summary ===", flush=True)
        print(f"run_dir        : {run_dir}")
        print(f"timesteps      : {model.num_timesteps} / {total}{' (interrupted)' if interrupted else ''}")
        print(f"wall time      : {wall / 60:.1f} min ({model.num_timesteps - start_step} steps this session)")
        print(f"dr stage       : {curriculum.dr_name}")
        print(f"best score     : {tuple(state.best_score) if state.best_score else 'n/a (no eval yet)'}")
        print(f"evals          : {history if history.exists() else 'none'}")
        print(f"isolation check: {'PASSED' if iso['passed'] else 'FAILED'} ({selected.name})", flush=True)
        if not iso["passed"]:
            print(f"  {iso['error']}", file=sys.stderr)
            return 3
        return 130 if interrupted else 0
    finally:
        vec_env.close()


if __name__ == "__main__":
    raise SystemExit(main())
