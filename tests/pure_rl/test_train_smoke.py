"""Tests for pure_rl.train: fast unit tests + a slow end-to-end smoke test (CLI in a subprocess).

Run:  python -m pytest tests/pure_rl/test_train_smoke.py -q          (all)
      python -m pytest tests/pure_rl/test_train_smoke.py -q -m "not slow"   (unit tests only)
"""

from __future__ import annotations

import copy
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from pure_rl.train import (
    CurriculumCallback,
    CurriculumState,
    aggregate_episode_stats,
    apply_cli_overrides,
    build_parser,
    check_dev_seeds,
    eval_score,
    p_ready_of,
    reset_mix_at,
    summarize_eval_episodes,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------------------
# Unit tests (fast, in-process)
# --------------------------------------------------------------------------------------
def test_dev_seed_assert_rejects_official_seeds():
    with pytest.raises(AssertionError):
        check_dev_seeds(list(range(10)))  # sealed official seeds 0..9
    with pytest.raises(AssertionError):
        check_dev_seeds([99, 100, 101])
    with pytest.raises(AssertionError):
        check_dev_seeds([])
    with pytest.raises(AssertionError):  # >= 100 but overlapping a (hypothetical) official range
        check_dev_seeds([100, 101], official_pair=[100, 105])
    assert check_dev_seeds([100, 101]) == [100, 101]


def test_config_dev_seeds_are_valid(cfg):
    from pure_rl.config import seed_range

    seeds = check_dev_seeds(seed_range(cfg["eval"]["dev_seeds"]), cfg["eval"]["official_seeds"])
    assert min(seeds) == 100 and len(seeds) == 30


def test_cli_overrides_applied(cfg):
    c = copy.deepcopy(cfg)
    args = build_parser().parse_args(
        ["--run-name", "x", "--steps", "123", "--n-envs", "3", "--reset-mix", "off", "--eval-freq", "7",
         "--seed", "5", "--device", "cpu", "--dev-seeds", "100", "101", "--learning-starts", "9"]
    )
    applied = apply_cli_overrides(c, args)
    assert c["training"]["total_timesteps"] == 123 and c["training"]["n_envs"] == 3
    assert c["training"]["eval_freq"] == 7 and c["training"]["seed"] == 5
    assert c["training"]["device"] == "cpu" and c["training"]["learning_starts"] == 9
    assert c["curriculum"]["reset_mix"]["enabled"] is False
    assert c["eval"]["dev_seeds"] == [100, 101]
    assert applied["training.total_timesteps"] == 123
    # untouched run keeps the original values
    assert cfg["training"]["total_timesteps"] == 1_000_000


def test_reset_mix_schedule(cfg):
    total = 1_000_000
    m0 = reset_mix_at(cfg, 0, total)
    assert m0 is not None and abs(sum(m0.values()) - 1.0) < 1e-9 and abs(m0["ready"] - 0.4) < 1e-9
    assert reset_mix_at(cfg, 199_999, total) == m0  # held until hold_frac * total
    mid = reset_mix_at(cfg, 400_000, total)  # halfway through the anneal (200k -> 600k)
    assert mid is not None and abs(sum(mid.values()) - 1.0) < 1e-9
    assert abs(mid["ready"] - (0.4 * 0.5 + 0.5)) < 1e-9 and abs(mid["grasped"] - 0.1) < 1e-9
    assert reset_mix_at(cfg, 600_000, total) is None  # pure 'ready' afterwards
    assert p_ready_of(None) == 1.0
    off = copy.deepcopy(cfg)
    off["curriculum"]["reset_mix"]["enabled"] = False
    assert reset_mix_at(off, 0, total) is None


def _eps(n_succ, n_fail, *, col=0, margin=4.0, yaw=2.0, rms=0.1, stage=5):
    eps = [{"success": True, "success_rule": True, "collision": False, "margin_mm": margin,
            "yaw_deg": yaw, "rms_da": rms, "max_stage": stage} for _ in range(n_succ)]
    eps += [{"success": False, "success_rule": False, "collision": i < col, "margin_mm": -9.0,
             "yaw_deg": 40.0, "rms_da": rms, "max_stage": 1} for i in range(n_fail)]
    return eps


def test_score_tuple_lexicographic():
    modes = ["clean", "std_stress"]
    good = {"clean": summarize_eval_episodes(_eps(8, 2)), "std_stress": summarize_eval_episodes(_eps(7, 3))}
    colliding = {"clean": summarize_eval_episodes(_eps(9, 1, col=1)), "std_stress": summarize_eval_episodes(_eps(9, 1, col=1))}
    s_good, s_col = eval_score(good, modes), eval_score(colliding, modes)
    # margin / yaw are averaged over successes only (the failures' -9 mm / 40 deg are ignored)
    assert good["clean"]["margin_mm"] == 4.0 and good["clean"]["yaw_deg"] == 2.0
    assert s_good[0] == round(0.8 + 0.7, 4) and s_good[1] == 0.0
    assert s_col[0] == round(1.8 - 2.0 * 0.2, 4)
    assert s_good > s_col  # 1.5 > 1.4: collision penalty weighs 2x
    # no successes at all -> margin / yaw contribute 0 and nothing crashes
    none = {m: summarize_eval_episodes(_eps(0, 5)) for m in modes}
    assert none["clean"]["margin_mm"] == 0.0 and eval_score(none, modes)[0] == 0.0
    # a still policy (no motion, no success, no collision) must not beat a successful one
    assert eval_score(good, modes) > eval_score(none, modes)


def _stat(kind, success, stage, *, reason="time_limit", col=False):
    return {"start_kind": kind, "is_success": success, "is_success_rule": success, "max_stage": stage,
            "reward_terms_sum": {"progress": 1.0, "time": -0.5}, "shield_hard_rate": 0.1,
            "any_collision": col, "termination_reason": reason, "steps": 100, "return": 2.0}


def test_aggregate_episode_stats():
    stats = [_stat("ready", True, 5, reason="success"), _stat("ready", False, 2), _stat("grasped", True, 4, col=True),
             _stat("pre_grasp", False, 0, reason="out_of_workspace")]
    out = aggregate_episode_stats(stats, "is_success")
    assert out["train/success"] == 0.5
    assert out["train/success_ready"] == 0.5 and out["train/success_grasped"] == 1.0
    assert out["train/success_pre_grasp"] == 0.0 and "train/success_above_target" not in out
    assert out["train/max_stage_mean"] == pytest.approx(11 / 4)
    assert out["train/stage_ge_1"] == 0.75 and out["train/stage_ge_5"] == 0.25
    assert out["reward/progress"] == 1.0 and out["reward/time"] == -0.5
    assert out["train/collision_rate"] == 0.25 and out["train/oob_rate"] == 0.25
    assert out["train/ep_len"] == 100.0 and out["train/shield_hard_rate"] == pytest.approx(0.1)
    assert aggregate_episode_stats([], "is_success") == {}


class _FakeVecEnv:
    def __init__(self):
        self.calls = []

    def env_method(self, name, *args):
        self.calls.append((name, args))
        return [None]


class _FakeLogger:
    def __init__(self):
        self.values = {}

    def record(self, key, value):
        self.values[key] = value


class _FakeModel:
    def __init__(self):
        self.num_timesteps = 0
        self.logger = _FakeLogger()
        self._env = _FakeVecEnv()

    def get_env(self):
        return self._env


def test_curriculum_dr_gate_and_state_roundtrip(cfg, tmp_path):
    model = _FakeModel()
    state_path = tmp_path / "curriculum_state.json"
    cb = CurriculumCallback(cfg, CurriculumState(), state_path, total_timesteps=1_000_000)
    cb.init_callback(model)
    cb.on_training_start({}, {})
    names = [c[0] for c in model._env.calls]
    assert names == ["set_dr", "set_reset_mix"] and model._env.calls[0][1] == ("clean",)
    assert model._env.calls[1][1][0]["ready"] == pytest.approx(0.4)

    cb.on_eval(30_000, 0.95)  # success is high enough but dwell (50k) not reached
    assert cb.dr_name == "clean"
    cb.on_eval(60_000, 0.50)  # dwell reached but success below the 0.70 gate
    assert cb.dr_name == "clean"
    cb.on_eval(60_000, 0.80)
    assert cb.dr_name == "train" and model._env.calls[-1] == ("set_dr", ("train",))
    assert cb.state.latest_clean_success is None  # a fresh eval is required for the next stage
    cb.on_eval(70_000, 0.99)  # new stage's dwell not reached
    assert cb.dr_name == "train"
    cb.on_eval(120_000, 0.90)
    assert cb.dr_name == "stress_ext"
    cb.on_eval(300_000, 0.99)  # last stage: stays
    assert cb.dr_name == "stress_ext" and cb.state.dr_stage == 2

    # state survives a JSON round trip (used by --resume)
    cb.state.best_score = [1.5, 0.0, 3.2]
    cb.save_state()
    restored = CurriculumState.load(state_path)
    assert restored.dr_stage == 2 and restored.dr_stage_start_step == 120_000
    assert restored.best_score == [1.5, 0.0, 3.2]

    # reset-mix pushes: only on meaningful change, and a final push of None
    model._env.calls.clear()
    cb.num_timesteps = 400_000
    cb._on_step()
    assert model._env.calls and model._env.calls[-1][0] == "set_reset_mix"
    n = len(model._env.calls)
    cb.num_timesteps = 401_500
    cb._on_step()  # p_ready moved by < 0.02: no new push
    assert len(model._env.calls) == n
    cb.num_timesteps = 650_000
    cb._on_step()
    assert model._env.calls[-1] == ("set_reset_mix", (None,))
    assert model.logger.values["curriculum/p_ready"] == 1.0
    n = len(model._env.calls)
    cb.num_timesteps = 700_000
    cb._on_step()
    assert len(model._env.calls) == n  # None is pushed only once


# --------------------------------------------------------------------------------------
# End-to-end smoke test (slow): CLI in a subprocess, then --resume
# --------------------------------------------------------------------------------------
def _run_cli(args, timeout=600):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", "pure_rl.train", *map(str, args)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout, env=env,
    )
    return proc, time.time() - t0


def _tail(proc, n=60):
    return "\n".join((proc.stdout + "\n--- stderr ---\n" + proc.stderr).splitlines()[-n:])


@pytest.mark.slow
def test_train_cli_smoke_and_resume(tmp_path):
    out_root = tmp_path / "out"
    run_dir = out_root / "smoke"
    common = [
        "--config", "pure_rl/config.yaml", "--run-name", "smoke", "--out-root", out_root,
        "--device", "cpu", "--n-envs", 2, "--eval-freq", 1000, "--checkpoint-freq", 1000,
        "--learning-starts", 200, "--buffer-size", 20000, "--batch-size", 64, "--dev-seeds", 100, 101,
    ]

    # ---- first run: 1500 steps
    proc, t_first = _run_cli([*common, "--steps", 1500])
    assert proc.returncode == 0, _tail(proc)
    print(f"\n[smoke] first run: {t_first:.0f}s")

    for rel in ("run_config.yaml", "reward_used.py", "final_model.zip", "best_model.zip",
                "isolation_check.json", "evals/history.csv", "checkpoints/replay_buffer.pkl",
                "checkpoints/curriculum_state.json"):
        assert (run_dir / rel).is_file(), f"missing {rel}\n{_tail(proc)}"
    assert any((run_dir / "tensorboard").rglob("events.out.tfevents.*"))
    assert (run_dir / "reward_used.py").read_text(encoding="utf-8") == (
        REPO_ROOT / "pure_rl" / "reward.py").read_text(encoding="utf-8")

    rc = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    assert rc["training"]["total_timesteps"] == 1500 and rc["eval"]["dev_seeds"] == [100, 101]
    assert rc["run_meta"]["config_hash"] and "git_commit" in rc["run_meta"]
    assert rc["run_meta"]["cli_overrides"]["training.n_envs"] == 2

    with open(run_dir / "evals" / "history.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 1 and int(rows[0]["timesteps"]) >= 1000
    assert {"clean_success", "std_stress_success", "score1", "score2", "score3"} <= set(rows[0])

    iso = json.loads((run_dir / "isolation_check.json").read_text(encoding="utf-8"))
    assert iso["passed"] is True and iso["max_critic_sensitivity"] == 0

    from pure_rl.policy import load_policy_cpu

    assert load_policy_cpu(run_dir / "final_model.zip").num_timesteps >= 1500
    assert sorted(p.name for p in (run_dir / "checkpoints").glob("model_*.zip")) == [
        "model_1000.zip", "model_1500.zip"]

    # ---- a second launch with the same run name must refuse to overwrite
    proc2, _ = _run_cli([*common, "--steps", 1500], timeout=120)
    assert proc2.returncode != 0 and "already exists" in proc2.stderr

    # ---- resume to 2500 steps
    proc3, t_resume = _run_cli(["--resume", run_dir, "--steps", 2500])
    assert proc3.returncode == 0, _tail(proc3)
    print(f"[smoke] resume run: {t_resume:.0f}s")
    assert "[resume]" in proc3.stdout
    assert load_policy_cpu(run_dir / "final_model.zip").num_timesteps >= 2500
    rc2 = yaml.safe_load((run_dir / "run_config.yaml").read_text(encoding="utf-8"))
    assert rc2["training"]["total_timesteps"] == 2500 and len(rc2["run_meta"]["resumes"]) == 1
    with open(run_dir / "evals" / "history.csv", newline="", encoding="utf-8") as f:
        rows2 = list(csv.DictReader(f))
    assert len(rows2) > len(rows) and int(rows2[-1]["timesteps"]) >= 2000
    assert json.loads((run_dir / "isolation_check.json").read_text(encoding="utf-8"))["passed"] is True
