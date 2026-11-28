#!/usr/bin/env python3
"""Interactive Real-Time MuJoCo Viewer for CandC-Phase2-Final (WSLg / Windows Desktop).

Equivalent to `python3 -m week12_sac.visualize --run baseline`, adapted for the 6-DOF
Advanced Pick-and-Place final policy (`models_rl/cand_c_phase2_best.zip`).

- Requires a GUI display (WSLg or Windows Desktop).
- In headless WSL2 without GUI, use offline dual-view MP4 recording instead:
    MUJOCO_GL=egl OMP_NUM_THREADS=1 python evaluate_final.py --official --record-video

Controls inside MuJoCo Viewer:
  - Space : Pause / Resume
  - R     : Restart / Advance to next seed
  - Q/Esc : Quit
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

import mujoco.viewer
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv
from phase2.eval_common import EVAL_MODES
from phase2.final_policy import load_policy_cpu, predict_actor_only, verify_actor_isolation

DEFAULT_MODEL = REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive MuJoCo Viewer for CandC-Phase2-Final.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to saved SAC .zip model.")
    parser.add_argument(
        "--mode",
        choices=["clean", "stress", "hard_stress"],
        default="clean",
        help="Stress level (default: clean).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[100, 101, 102, 103, 104],
        help="Seeds to play in sequence (default: dev seeds 100..104).",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Play official Seed 0..9 in sequence (Clean / DR OFF).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0 = exact real-time).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if sys.platform != "win32" and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print(
            "[ERROR] GUI 디스플레이(DISPLAY / WAYLAND_DISPLAY)가 연결되어 있지 않습니다.\n"
            "  - WSLg GUI 세션 또는 Windows 데스크톱에서 실행하거나,\n"
            "  - 헤드리스 WSL2에서는 아래 명령으로 1.0x 듀얼뷰 MP4 영상을 생성해 재생하세요:\n"
            "      MUJOCO_GL=egl OMP_NUM_THREADS=1 /home/yangys/miniforge3/envs/lerobot/bin/python "
            "evaluate_final.py --official --record-video",
            file=sys.stderr,
        )
        sys.exit(1)

    torch.set_num_threads(1)
    model_path = args.model.resolve()
    policy = load_policy_cpu(model_path)
    iso = verify_actor_isolation(policy)
    print(f"Loaded: {model_path.name} | 24D Actor isolation PASS: {iso}", flush=True)

    seeds = list(range(0, 10)) if args.official else list(args.seeds)
    mode = "clean" if args.official else args.mode
    env = PickPlaceSkill6DEnv(dr_config=EVAL_MODES[mode](), asymmetric=False)

    paused = False
    pause_ev = threading.Event()
    quit_ev = threading.Event()
    render_every = 15  # 0.03 s per viewer sync (~33 Hz smooth playback)
    dt_target = (render_every * env.model.opt.timestep) / max(args.speed, 0.1)

    def on_key(key: int) -> None:
        if key == ord(" "):
            pause_ev.set()
        elif key in (ord("q"), ord("Q"), 256):
            quit_ev.set()

    print(f"Interactive Viewer started | mode={mode} | seeds={seeds} | speed={args.speed:.1f}x")
    print("Keys: Space=Pause/Resume, Q/Esc=Quit", flush=True)

    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=on_key) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0.31, 0.0, 0.08)
            viewer.cam.distance = 0.72
            viewer.cam.azimuth = 140.0
            viewer.cam.elevation = -28.0

        step_count = 0
        last_sync = time.perf_counter()

        def sim_hook(_env: PickPlaceSkill6DEnv) -> None:
            nonlocal paused, step_count, last_sync
            if quit_ev.is_set() or not viewer.is_running():
                return
            step_count += 1
            if step_count % render_every == 0:
                viewer.sync()
                now = time.perf_counter()
                rem = dt_target - (now - last_sync)
                if rem > 0:
                    time.sleep(rem)
                last_sync = time.perf_counter()
                while True:
                    if pause_ev.is_set():
                        pause_ev.clear()
                        paused = not paused
                    if not paused or quit_ev.is_set() or not viewer.is_running():
                        break
                    viewer.sync()
                    time.sleep(0.03)
                    last_sync = time.perf_counter()

        env._sim_step_hook = sim_hook

        for idx, seed in enumerate(seeds, start=1):
            if quit_ev.is_set() or not viewer.is_running():
                break
            obs, _ = env.reset(seed=int(seed))
            step_count = 0
            last_sync = time.perf_counter()
            viewer.sync()
            sx, sy, syaw = env._spawn
            print(
                f"\n[Trial {idx:02d}/{len(seeds):02d} | Seed {seed}] "
                f"Spawn=({sx:.3f}, {sy:+.3f}, {np.degrees(syaw):+5.1f} deg)",
                flush=True,
            )
            done = False
            info = {}
            while not done and viewer.is_running() and not quit_ev.is_set():
                act = predict_actor_only(policy, obs)
                obs, _, term, trunc, info = env.step(act)
                done = bool(term or trunc)
            if done:
                tag = "PASS" if info["is_success"] else f"FAIL ({info['termination_reason']})"
                print(
                    f"  -> {tag} | Margin={info['margin_mm']:+.2f}mm | "
                    f"|yaw|={info['final_abs_ym90_deg']:.2f}° | Time={info['elapsed_time_s']:.2f}s",
                    flush=True,
                )
                time.sleep(0.8)

    env._sim_step_hook = None
    env.close()


if __name__ == "__main__":
    main()
