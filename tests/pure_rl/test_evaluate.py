"""Tests for pure_rl.evaluate / pure_rl.video (run: python -m pytest tests/pure_rl/test_evaluate.py -q)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from pure_rl.evaluate import RandomPolicy, ZeroPolicy, main, run_episodes

DEV_SEEDS = [100, 101]


@pytest.fixture(scope="module")
def env(cfg):
    from pure_rl.env import PickPlace10HzEnv

    return PickPlace10HzEnv(cfg, dr="clean")


@pytest.mark.slow
def test_zero_policy_never_succeeds(env):
    rows = run_episodes(env, ZeroPolicy(), DEV_SEEDS)
    assert len(rows) == 2
    for r in rows:
        assert r["is_success"] is False
        assert r["termination_reason"] == "time_limit"
        assert r["steps"] == 300
        assert abs(r["elapsed_s"] - 30.0) < 0.2
        assert r["seed"] in DEV_SEEDS and r["mode"] == "clean"


def test_random_policy_runs(env):
    rows = run_episodes(env, RandomPolicy(), [100], max_steps=40)
    assert len(rows) == 1 and rows[0]["steps"] == 40
    assert rows[0]["termination_reason"] in ("max_steps_cap", "out_of_workspace", "time_limit")
    # reproducible: same seed -> same trajectory
    again = run_episodes(env, RandomPolicy(), [100], max_steps=40)
    assert again[0]["return"] == pytest.approx(rows[0]["return"])


def test_dev_rejects_sealed_seed(capsys):
    with pytest.raises(AssertionError):
        main(["dev", "--model", "zero", "--seeds", "5-8", "--modes", "clean"])


def test_official_rejects_zero_model():
    with pytest.raises(SystemExit):
        main(["official", "--model", "zero"])


@pytest.mark.slow
def test_video_one_short_trial(env, tmp_path):
    cv2 = pytest.importorskip("cv2")
    from pure_rl.video import HUD_H, DualViewRecorder

    path = tmp_path / "t.mp4"
    n_steps = 20
    rec = DualViewRecorder(env, path)
    try:
        rows = run_episodes(env, ZeroPolicy(), [100], recorder=rec, max_steps=n_steps)
        rec.write_summary_card(rows, "zero")
        expected = rec.n_frames
    finally:
        rec.close()
    assert env._substep_hook is None
    assert path.exists() and path.stat().st_size > 0
    # t=0 frame + 2 frames per 0.1 s step + 1 s banner (20 frames) + 4 s card (80 frames)
    assert expected == 1 + 2 * n_steps + 20 + 80
    cap = cv2.VideoCapture(str(path))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 1280
        assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 480 + HUD_H
        assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(20.0)
        n_read = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        assert abs(n_read - expected) <= 2
        ok, frame = cap.read()
        assert ok and frame.shape == (480 + HUD_H, 1280, 3)
        assert frame.std() > 5  # not a blank render
    finally:
        cap.release()
