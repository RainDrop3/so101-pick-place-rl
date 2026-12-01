"""Evaluation CLI for the pure 10 Hz SAC pick-and-place policy.

    python -m pure_rl.evaluate dev --model PATH|zero|random [--modes clean,std_stress,hard_stress]
                                   [--seeds 100-129] [--video] [--out DIR]
    python -m pure_rl.evaluate official --model PATH [--video] [--out DIR] [--force]

`dev` uses seeds >= 100 only (Seed 0~9 are sealed for the official run, which evaluates mode `clean`
exactly once).  `run_episodes` is reusable from training code.

NOTE: this module must not import mujoco / pure_rl.env at import time, so that main() can set
MUJOCO_GL=egl on Linux before mujoco is first imported when --video is requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

CSV_FIELDS = [
    "trial", "seed", "mode", "spawn_x", "spawn_y", "spawn_yaw_deg", "is_success", "is_success_rule",
    "termination_reason", "elapsed_s", "steps", "max_stage", "margin_mm", "final_abs_yaw90_deg",
    "any_collision", "monitor_hit", "min_monitor_clear_mm", "shield_hard_rate", "rms_da", "return",
]
DEV_MIN_SEED = 100
DEFAULT_MODES = ("clean", "std_stress", "hard_stress")


# ---------------------------------------------------------------------------------------- policies
class ZeroPolicy:
    def __call__(self, obs: dict) -> np.ndarray:
        return np.zeros(6, dtype=np.float32)


class RandomPolicy:
    """Uniform[-1, 1]^6, re-seeded from the trial seed so every run is reproducible."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(int(seed))

    def __call__(self, obs: dict) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=6).astype(np.float32)


class ModelPolicy:
    def __init__(self, model: Any) -> None:
        self.model = model

    def __call__(self, obs: dict) -> np.ndarray:
        from .policy import predict_actor_only

        return predict_actor_only(self.model, obs["actor"])


# ---------------------------------------------------------------------------------------- episodes
def run_episodes(
    env: Any,
    policy_fn: Callable[[dict], np.ndarray],
    seeds: Sequence[int],
    *,
    recorder: Any = None,
    max_steps: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Run one deterministic episode per seed from the default ready start; return one row per trial.

    `max_steps` (tests only) stops an episode early; its termination_reason is then "max_steps_cap".
    If `policy_fn` has a `reset(seed)` method it is called before every trial.
    """
    rows: list[dict[str, Any]] = []
    n = len(seeds)
    for i, seed in enumerate(seeds, start=1):
        obs, info = env.reset(seed=int(seed))
        if hasattr(policy_fn, "reset"):
            policy_fn.reset(int(seed))
        if recorder is not None:
            recorder.start_trial(i, n, int(seed), info)
        stats: Optional[dict[str, Any]] = None
        last: dict[str, Any] = {}
        n_steps = 0
        while True:
            obs, _r, terminated, truncated, last = env.step(policy_fn(obs))
            n_steps += 1
            if recorder is not None:
                recorder.update_info(last)
            if terminated or truncated:
                stats = last["episode_stats"]
                break
            if max_steps is not None and n_steps >= max_steps:
                break
        if stats is None:  # capped (tests)
            stats = env.episode_stats("max_steps_cap", float(last.get("margin_mm", 0.0)))
        sx, sy, syaw = stats["spawn"]
        row = {
            "trial": i,
            "seed": int(seed),
            "mode": stats["dr"],
            "spawn_x": float(sx),
            "spawn_y": float(sy),
            "spawn_yaw_deg": float(np.degrees(syaw)),
            "is_success": bool(stats["is_success"]),
            "is_success_rule": bool(stats["is_success_rule"]),
            "termination_reason": stats["termination_reason"],
            "elapsed_s": float(stats["elapsed_s"]),
            "steps": int(stats["steps"]),
            "max_stage": int(stats["max_stage"]),
            "margin_mm": float(stats["margin_mm"]),
            "final_abs_yaw90_deg": float(stats["final_abs_yaw90_deg"]),
            "any_collision": bool(stats["any_collision"]),
            "monitor_hit": bool(stats["monitor_hit"]),
            "min_monitor_clear_mm": float(stats["min_monitor_clear_mm"]),
            "shield_hard_rate": float(stats["shield_hard_rate"]),
            "rms_da": float(stats["rms_da"]),
            "return": float(stats["return"]),
        }
        rows.append(row)
        if recorder is not None:
            recorder.finish_trial(row)
    return rows


# ---------------------------------------------------------------------------------------- summary
def _git_hash() -> Optional[str]:
    try:
        from .config import REPO_ROOT

        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=10
        )
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = [r for r in rows if r["is_success"]]
    rule = [r for r in rows if r["is_success_rule"]]

    def mean(key: str, subset: Optional[list] = None) -> Optional[float]:
        src = rows if subset is None else subset
        return float(np.mean([r[key] for r in src])) if src else None

    return {
        "n_episodes": n,
        "success_count": len(ok),
        "success_rate": len(ok) / max(1, n),
        "success_rule_count": len(rule),
        "success_rule_rate": len(rule) / max(1, n),
        "collision_count": sum(r["any_collision"] for r in rows),
        "collision_rate": sum(r["any_collision"] for r in rows) / max(1, n),
        "monitor_hit_rate": sum(r["monitor_hit"] for r in rows) / max(1, n),
        "termination_reasons": dict(Counter(str(r["termination_reason"]) for r in rows)),
        "mean_margin_mm": mean("margin_mm"),
        "mean_elapsed_s": mean("elapsed_s"),
        "mean_elapsed_s_success": mean("elapsed_s", ok),
        "mean_final_abs_yaw90_deg": mean("final_abs_yaw90_deg"),
        "mean_max_stage": mean("max_stage"),
        "mean_shield_hard_rate": mean("shield_hard_rate"),
        "mean_rms_da": mean("rms_da"),
        "mean_return": mean("return"),
    }


def write_trials_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# ---------------------------------------------------------------------------------------- CLI
def parse_seed_arg(text: str) -> list[int]:
    text = text.strip()
    if "-" in text and "," not in text:
        lo, hi = text.split("-", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in text.split(",") if s.strip()]


def _build_policy(spec: str) -> tuple[Callable[[dict], np.ndarray], str, Optional[Path], Any]:
    """Return (policy_fn, display name, model path or None, loaded model or None)."""
    if spec == "zero":
        return ZeroPolicy(), "zero", None, None
    if spec == "random":
        return RandomPolicy(), "random", None, None
    path = Path(spec).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {path}")
    from .policy import load_policy_cpu

    model = load_policy_cpu(path)
    return ModelPolicy(model), path.stem, path, model


def _eval_one_mode(
    cfg: dict, policy_fn: Any, policy_name: str, model_path: Optional[Path], isolation: Optional[dict],
    mode: str, seeds: list[int], out_dir: Path, video: bool, split: str,
) -> dict[str, Any]:
    from .config import config_hash
    from .env import PickPlace10HzEnv

    env = PickPlace10HzEnv(cfg, dr=mode)
    recorder = None
    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{split}_{mode}_{policy_name}.mp4"
    if video:
        from .video import DualViewRecorder

        recorder = DualViewRecorder(env, video_path)
    t0 = time.time()
    try:
        rows = run_episodes(env, policy_fn, seeds, recorder=recorder)
        if recorder is not None:
            recorder.write_summary_card(rows, policy_name)
    finally:
        if recorder is not None:
            recorder.close()
    wall = time.time() - t0

    write_trials_csv(out_dir / "trials.csv", rows)
    summary = {
        "split": split,
        "mode": mode,
        "policy": policy_name,
        "seeds": [int(s) for s in seeds],
        **summarize(rows),
        "wall_time_s": wall,
        "wall_time_per_episode_s": wall / max(1, len(rows)),
        "video": str(video_path) if video else None,
        "git_commit": _git_hash(),
        "config_hash": config_hash(cfg),
        "model_path": str(model_path) if model_path else None,
        "model_sha256": _sha256(model_path) if model_path else None,
        "actor_isolation": isolation,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    if split == "official":
        summary["trials"] = rows
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=_json_default)
    return summary


def _print_table(summaries: list[dict[str, Any]]) -> None:
    hdr = f"{'mode':<12s} {'N':>4s} {'success':>9s} {'rule':>9s} {'collis':>7s} {'margin_mm':>10s} {'t_succ_s':>9s} {'s/ep':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for s in summaries:
        tsucc = s["mean_elapsed_s_success"]
        print(
            f"{s['mode']:<12s} {s['n_episodes']:>4d} "
            f"{100 * s['success_rate']:>7.1f}% {100 * s['success_rule_rate']:>7.1f}% "
            f"{100 * s['collision_rate']:>6.1f}% {s['mean_margin_mm']:>10.2f} "
            f"{'-' if tsucc is None else format(tsucc, '.2f'):>9s} {s['wall_time_per_episode_s']:>6.1f}"
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m pure_rl.evaluate", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev", help="development evaluation on seeds >= 100")
    d.add_argument("--model", required=True, help="model .zip path, or 'zero' / 'random'")
    d.add_argument("--modes", default=",".join(DEFAULT_MODES))
    d.add_argument("--seeds", default=None, help="e.g. 100-129 or 100,101 (default: eval.dev_seeds)")
    d.add_argument("--video", action="store_true")
    d.add_argument("--out", default=None)
    o = sub.add_parser("official", help="sealed Seed 0~9 evaluation (mode clean, run once)")
    o.add_argument("--model", required=True, help="model .zip path")
    o.add_argument("--video", action="store_true")
    o.add_argument("--out", default=None)
    o.add_argument("--force", action="store_true", help="overwrite an existing official result")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    # Headless Linux/WSL2 rendering: must be set before mujoco is imported.
    if args.video and sys.platform.startswith("linux") and not os.environ.get("MUJOCO_GL"):
        os.environ["MUJOCO_GL"] = "egl"

    from .config import REPO_ROOT, load_config, seed_range

    cfg = load_config()
    if args.cmd == "official":
        if args.model in ("zero", "random"):
            raise SystemExit("official evaluation needs a real model path (no zero/random)")
        seeds = seed_range(cfg["eval"]["official_seeds"])
        modes = ["clean"]
    else:
        seeds = parse_seed_arg(args.seeds) if args.seeds else seed_range(cfg["eval"]["dev_seeds"])
        assert min(seeds) >= DEV_MIN_SEED, f"dev seeds must be >= {DEV_MIN_SEED} (Seed 0~9 are sealed): {seeds}"
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        for m in modes:
            if m not in cfg["dr_presets"]:
                raise SystemExit(f"unknown mode {m!r}; available: {sorted(cfg['dr_presets'])}")

    if args.cmd == "official":
        stem = Path(args.model).stem
        out_dir = Path(args.out) if args.out else REPO_ROOT / "outputs" / "pure_rl" / "official" / stem
        if (out_dir / "summary.json").exists() and not args.force:
            raise SystemExit(f"{out_dir / 'summary.json'} already exists: official seeds are evaluated once (use --force)")

    policy_fn, name, model_path, model = _build_policy(args.model)
    isolation = None
    if model is not None:
        from .policy import verify_actor_isolation

        isolation = verify_actor_isolation(model, 64)

    summaries = []
    for mode in modes:
        if args.cmd == "official":
            out_dir = Path(args.out) if args.out else REPO_ROOT / "outputs" / "pure_rl" / "official" / name
        elif args.out:
            out_dir = Path(args.out) / mode
        else:
            out_dir = REPO_ROOT / "outputs" / "pure_rl" / "eval" / f"{name}_{mode}"
        print(f"[{args.cmd}] policy={name} mode={mode} seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) -> {out_dir}")
        summaries.append(
            _eval_one_mode(cfg, policy_fn, name, model_path, isolation, mode, seeds, out_dir, args.video, args.cmd)
        )
    _print_table(summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
