#!/usr/bin/env python3
"""Final Evaluation & TERM_PROJECT.pdf Video Recorder for CandC-Phase2-Final.

- Strictly reloads models_rl/cand_c_phase2_best.zip via SAC.load().
- Verifies 24D real-world Actor isolation (max_critic_sensitivity == 0.0) & LayerNorm layers.
- Saves practice.md / pick_place style outputs:
    * evaluation_summary.json
    * evaluation_episodes.csv  (Trial, Seed, spawn x/y/yaw, success, termination_reason, time, margin, yaw, funnel)
- Optional --record-video (MUJOCO_GL=egl):
    * Dual-view side-by-side (front_view | top_view, 1280x540, 20 FPS = exact 1.0x real-time)
    * Unedited inside every trial (captures every 25 physics steps = 0.05 s)
    * On-screen HUD: Trial #, Seed, Sim Time, Phase, Lift Height, Target Margin, 2.0s Hold Timer
    * End summary screen displaying all trials' PASS/FAIL and overall success rate (TERM_PROJECT.pdf p.4)

Examples:
  # Quick smoke check (Seed 100, Clean) + video test:
  MUJOCO_GL=egl OMP_NUM_THREADS=1 python evaluate_final.py --mode clean --seeds 100 --record-video

  # Official sealed final evaluation (Seed 0..9, Clean DR OFF) + submission MP4:
  MUJOCO_GL=egl OMP_NUM_THREADS=1 python evaluate_final.py --official --record-video
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

# Set headless OpenGL backend BEFORE mujoco is imported via phase1.skill_env
if "--record-video" in sys.argv and sys.platform != "win32" and "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "egl"

import numpy as np
import torch
from stable_baselines3 import SAC

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase1.skill_env import DRConfig, PickPlaceSkill6DEnv
from phase2.eval_common import DEV_SEEDS, EVAL_MODES
from phase2.final_policy import load_policy_cpu, predict_actor_only, verify_actor_isolation

DEFAULT_MODEL = REPO_ROOT / "models_rl" / "cand_c_phase2_best.zip"
PHASE_NAMES = {
    0: "Step 0: 6D Pick Approach",
    1: "Step 1: Gripper Close & Lift",
    2: "Step 2: 6D Transport & Lower",
    3: "Step 3: Soft-Drop & 2.0s Hold",
    4: "Done",
}


class DualViewVideoRecorder:
    """Exact 1.0x real-time (20 FPS) dual-view (front_view | top_view) MuJoCo video recorder."""

    def __init__(self, env: PickPlaceSkill6DEnv, out_path: Path, fps: float = 20.0) -> None:
        import cv2
        import mujoco

        self._cv2 = cv2
        self._mujoco = mujoco
        self.env = env
        self.out_path = out_path
        self.fps = float(fps)
        self.hud_h = 64
        self.cam_w = 640
        self.cam_h = 480
        self.frame_w = self.cam_w * 2
        self.frame_h = self.cam_h + self.hud_h
        self.frame_skip = max(1, int(round((1.0 / self.fps) / env.model.opt.timestep)))

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (self.frame_w, self.frame_h))
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter at {self.out_path}")

        self.renderer = mujoco.Renderer(env.model, height=self.cam_h, width=self.cam_w)
        self._trial_idx = 0
        self._n_trials = 1
        self._seed = 0
        self._step_counter = 0
        self._last_frame: np.ndarray | None = None

    def start_trial(self, trial_idx: int, n_trials: int, seed: int) -> None:
        self._trial_idx = trial_idx
        self._n_trials = n_trials
        self._seed = seed
        self._step_counter = 0
        self._write_live_frame()

    def on_sim_step(self, _env: PickPlaceSkill6DEnv) -> None:
        self._step_counter += 1
        if self._step_counter % self.frame_skip == 0:
            self._write_live_frame()

    def _render_dual_bgr(self) -> np.ndarray:
        cv2 = self._cv2
        self.renderer.update_scene(self.env.data, camera="front_view")
        front_rgb = self.renderer.render()
        self.renderer.update_scene(self.env.data, camera="top_view")
        top_rgb = self.renderer.render()

        front_bgr = cv2.cvtColor(front_rgb, cv2.COLOR_RGB2BGR)
        top_bgr = cv2.cvtColor(top_rgb, cv2.COLOR_RGB2BGR)

        # View labels
        cv2.rectangle(front_bgr, (8, 8), (150, 34), (20, 20, 20), -1)
        cv2.putText(front_bgr, "FRONT VIEW", (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(top_bgr, (8, 8), (132, 34), (20, 20, 20), -1)
        cv2.putText(top_bgr, "TOP VIEW", (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)

        body = np.concatenate([front_bgr, top_bgr], axis=1)
        # Subtle divider line between views
        body[:, self.cam_w - 1 : self.cam_w + 1] = (60, 60, 60)
        return body

    def _write_live_frame(self, banner: str | None = None, banner_color: tuple[int, int, int] = (40, 190, 90)) -> None:
        cv2 = self._cv2
        body = self._render_dual_bgr()
        hud = np.full((self.hud_h, self.frame_w, 3), 24, dtype=np.uint8)

        t_s = float(self.env.data.time)
        lift_mm = self.env.mon.cube_bottom_above_surface(self.env.data) * 1000.0
        margin_mm = self.env.mon.target_margin_mm(self.env.data)
        hold_s = min(self.env._hold_steps * 0.05, 2.00)
        phase_str = PHASE_NAMES.get(self.env._phase, f"Phase {self.env._phase}")
        sx, sy, syaw = self.env._spawn

        line1 = (
            f"Trial {self._trial_idx:02d}/{self._n_trials:02d}  |  "
            f"Seed {self._seed}  |  "
            f"Sim Time: {t_s:05.2f}s / 30.00s  |  "
            f"Spawn: ({sx:.3f}, {sy:+.3f}, {np.degrees(syaw):+5.1f} deg)"
        )
        line2 = (
            f"{phase_str:30s}  |  "
            f"Lift: {lift_mm:+5.1f} mm  |  "
            f"Margin: {margin_mm:+5.1f} mm  |  "
            f"2s Hold: {hold_s:4.2f} / 2.00s"
        )
        cv2.putText(hud, line1, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 245, 245), 2, cv2.LINE_AA)
        cv2.putText(hud, line2, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 225, 255), 1, cv2.LINE_AA)

        frame = np.vstack([hud, body])
        if banner:
            cv2.rectangle(frame, (self.frame_w // 2 - 330, self.frame_h - 68), (self.frame_w // 2 + 330, self.frame_h - 18), (20, 20, 20), -1)
            cv2.rectangle(frame, (self.frame_w // 2 - 330, self.frame_h - 68), (self.frame_w // 2 + 330, self.frame_h - 18), banner_color, 2)
            cv2.putText(
                frame, banner, (self.frame_w // 2 - 312, self.frame_h - 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, banner_color, 2, cv2.LINE_AA,
            )
        self._last_frame = frame
        self.writer.write(frame)

    def finish_trial_banner(self, row: dict[str, Any], duration_s: float = 0.8) -> None:
        tag = "SUCCESS (PASS)" if row["is_success"] else f"FAIL ({row['termination_reason']})"
        color = (60, 220, 100) if row["is_success"] else (70, 80, 240)
        banner = (
            f"Trial {row['trial']:02d} [Seed {row['seed']}]: {tag} | "
            f"Margin {row['margin_mm']:+.2f}mm | {row['elapsed_time_s']:.2f}s"
        )
        self._write_live_frame(banner=banner, banner_color=color)
        assert self._last_frame is not None
        for _ in range(max(1, int(round(duration_s * self.fps))) - 1):
            self.writer.write(self._last_frame)

    def write_summary_card(self, episodes: list[dict[str, Any]], summary: dict[str, Any], duration_s: float = 4.0) -> None:
        cv2 = self._cv2
        card = np.full((self.frame_h, self.frame_w, 3), 22, dtype=np.uint8)
        n_succ = summary["success_count"]
        n_tot = summary["num_episodes"]
        rate = 100.0 * summary["success_rate"]
        title = f"FINAL EVALUATION SUMMARY  -  Success: {n_succ}/{n_tot} ({rate:.1f}%)"
        cv2.putText(card, title, (40, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 235, 130), 2, cv2.LINE_AA)
        sub = (
            f"Policy: CandC-Phase2-Final (Asymmetric LayerNorm SAC, 24D Real-World Actor)  |  "
            f"Mean Margin: {summary['margin_mm_mean']:+.2f}mm (min {summary['margin_mm_min']:+.2f}mm)  |  "
            f"Mean |yaw|: {summary['final_abs_ym90_deg_mean']:.2f} deg"
        )
        cv2.putText(card, sub, (40, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 220, 240), 1, cv2.LINE_AA)
        cv2.line(card, (40, 104), (self.frame_w - 40, 104), (90, 90, 90), 1)

        header = f"{'Trial':>5s}  {'Seed':>4s}  {'Spawn (x, y, yaw)':>26s}  {'Result':>8s}  {'Reason':>18s}  {'Margin':>9s}  {'|yaw|':>7s}  {'Time':>7s}"
        cv2.putText(card, header, (40, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 160), 1, cv2.LINE_AA)
        y = 166
        step_y = min(32, max(22, (self.frame_h - 190) // max(1, len(episodes))))
        for row in episodes[:12]:
            res_str = "PASS" if row["is_success"] else "FAIL"
            col = (90, 235, 130) if row["is_success"] else (80, 90, 245)
            spawn_s = f"({row['spawn_x']:.3f}, {row['spawn_y']:+.3f}, {row['spawn_yaw_deg']:+5.1f}d)"
            line = (
                f"  #{row['trial']:02d}  {row['seed']:4d}  {spawn_s:>26s}  {res_str:>8s}  "
                f"{row['termination_reason']:>18s}  {row['margin_mm']:+7.2f}mm  "
                f"{row['final_abs_ym90_deg']:5.2f}d  {row['elapsed_time_s']:5.2f}s"
            )
            cv2.putText(card, line, (40, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
            y += step_y

        for _ in range(max(1, int(round(duration_s * self.fps)))):
            self.writer.write(card)

    def close(self) -> None:
        self.writer.release()
        self.renderer.close()


def run_evaluation(
    policy: SAC,
    env: PickPlaceSkill6DEnv,
    *,
    seeds: list[int],
    mode: str,
    recorder: DualViewVideoRecorder | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    env.dr = EVAL_MODES[mode]()
    episodes: list[dict[str, Any]] = []
    funnel_keys = ("reach", "grasp", "lift", "transport", "release", "hold2s")

    for idx, seed in enumerate(seeds, start=1):
        obs, _ = env.reset(seed=int(seed))
        if recorder is not None:
            env._sim_step_hook = recorder.on_sim_step
            recorder.start_trial(idx, len(seeds), int(seed))
        else:
            env._sim_step_hook = None

        done = False
        total_rew = 0.0
        info: dict[str, Any] = {}
        while not done:
            act = predict_actor_only(policy, obs)
            obs, rew, term, trunc, info = env.step(act)
            total_rew += float(rew)
            done = bool(term or trunc)

        env._sim_step_hook = None
        sx, sy, syaw = info["spawn"]
        row = {
            "trial": idx,
            "seed": int(seed),
            "mode": mode,
            "spawn_x": round(float(sx), 4),
            "spawn_y": round(float(sy), 4),
            "spawn_yaw_deg": round(float(np.degrees(syaw)), 2),
            "is_success": bool(info["is_success"]),
            "termination_reason": str(info["termination_reason"]),
            "elapsed_time_s": round(float(info["elapsed_time_s"]), 2),
            "margin_mm": round(float(info["margin_mm"]), 2),
            "final_abs_ym90_deg": round(float(info["final_abs_ym90_deg"]), 2),
            "abnormal_collision": bool(info["abnormal_collision"]),
            "monitor_hit": bool(info["monitor_hit"]),
            "min_monitor_clear_mm": round(float(info["min_monitor_clear_mm"]), 1),
            "total_reward": round(total_rew, 3),
        }
        for k in funnel_keys:
            row[f"funnel_{k}"] = bool(info["funnel"][k])
        episodes.append(row)

        if recorder is not None:
            recorder.finish_trial_banner(row)

        tag = "PASS" if row["is_success"] else "FAIL"
        print(
            f"  Trial {idx:02d}/{len(seeds):02d} (Seed {seed:3d}) [{mode:11s}]: {tag} ({row['termination_reason']}) | "
            f"Spawn=({row['spawn_x']:.3f},{row['spawn_y']:+.3f},{row['spawn_yaw_deg']:+5.1f}°) | "
            f"Margin={row['margin_mm']:+5.2f}mm | |yaw|={row['final_abs_ym90_deg']:4.2f}° | "
            f"Time={row['elapsed_time_s']:4.2f}s | Col={row['abnormal_collision']} | MonClr={row['min_monitor_clear_mm']:5.1f}mm",
            flush=True,
        )

    n = len(episodes)
    succ = [r for r in episodes if r["is_success"]]
    margins = [r["margin_mm"] for r in episodes if r["margin_mm"] > -50.0]
    yaws = [r["final_abs_ym90_deg"] for r in episodes if r["margin_mm"] > -50.0]
    times = [r["elapsed_time_s"] for r in succ]
    mon_clrs = [r["min_monitor_clear_mm"] for r in episodes if r["min_monitor_clear_mm"] < 900.0]

    funnel_counts = {k: sum(r[f"funnel_{k}"] for r in episodes) for k in funnel_keys}
    summary = {
        "mode": mode,
        "num_episodes": n,
        "success_count": len(succ),
        "success_rate": round(len(succ) / n, 4),
        "margin_mm_mean": round(float(np.mean(margins)), 3) if margins else -99.0,
        "margin_mm_min": round(float(np.min(margins)), 3) if margins else -99.0,
        "final_abs_ym90_deg_mean": round(float(np.mean(yaws)), 3) if yaws else 45.0,
        "mean_success_time_s": round(float(np.mean(times)), 2) if times else 0.0,
        "abnormal_collision_count": sum(r["abnormal_collision"] for r in episodes),
        "abnormal_collision_rate": round(sum(r["abnormal_collision"] for r in episodes) / n, 4),
        "monitor_hit_count": sum(r["monitor_hit"] for r in episodes),
        "min_monitor_clear_mm_min": round(float(np.min(mon_clrs)), 1) if mon_clrs else 999.0,
        "funnel_counts": funnel_counts,
        "funnel_rates": {k: round(v / n, 4) for k, v in funnel_counts.items()},
    }
    return summary, episodes


def save_practice_style_outputs(
    out_dir: Path,
    summary: dict[str, Any],
    episodes: list[dict[str, Any]],
    *,
    model_path: Path,
    isolation: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    full_summary = {
        "model": str(model_path),
        "actor_isolation_test": isolation,
        **summary,
    }
    (out_dir / "evaluation_summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (out_dir / "evaluation_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
        writer.writeheader()
        writer.writerows(episodes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate CandC-Phase2-Final 6-DOF Pick-and-Place policy and optionally record 1.0x MP4."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to saved SAC .zip model.")
    parser.add_argument(
        "--mode",
        choices=["clean", "stress", "hard_stress", "all"],
        default="clean",
        help="Stress level for dev evaluation (default: clean; ignored when --official is set).",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit list of seeds (default: dev seeds 100..129; overridden by --official -> 0..9).",
    )
    parser.add_argument(
        "--official",
        action="store_true",
        help="Run official sealed benchmark on Seed 0..9 (Clean / DR OFF).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write evaluation_summary.json and evaluation_episodes.csv.",
    )
    parser.add_argument(
        "--record-video",
        nargs="?",
        const="AUTO",
        default=None,
        help="Record 1.0x unedited dual-view MP4 (optional path; defaults inside output-dir).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    if args.record_video is not None and sys.platform != "win32" and "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "egl"

    model_path = args.model.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")

    print(f"Loading policy on CPU via SAC.load(): {model_path}", flush=True)
    policy = load_policy_cpu(model_path)
    iso = verify_actor_isolation(policy)
    print(f"24D real-world Actor isolation & LayerNorm check PASS: {iso}", flush=True)

    env = PickPlaceSkill6DEnv(dr_config=DRConfig.clean(), asymmetric=False)

    if args.official:
        seeds = list(range(0, 10))
        modes = ["clean"]
        out_dir = args.output_dir or (REPO_ROOT / "outputs" / "final_6dof" / "evaluation_official")
        print("\n=== OFFICIAL FINAL EVALUATION (Seed 0..9, Clean / DR OFF) ===", flush=True)
    else:
        seeds = args.seeds if args.seeds is not None else DEV_SEEDS
        modes = list(EVAL_MODES.keys()) if args.mode == "all" else [args.mode]
        out_dir = args.output_dir or (REPO_ROOT / "outputs" / "final_6dof" / "evaluation_dev")
        print(f"\n=== DEV EVALUATION (Seeds={seeds[0]}..{seeds[-1]} [{len(seeds)}], Modes={modes}) ===", flush=True)

    for mode in modes:
        mode_dir = out_dir if len(modes) == 1 else (out_dir / mode)
        recorder: DualViewVideoRecorder | None = None
        video_path: Path | None = None
        if args.record_video is not None:
            if args.record_video == "AUTO":
                fname = "official_seed0_9.mp4" if args.official else f"dev_{mode}.mp4"
                video_path = mode_dir / fname
            else:
                video_path = Path(args.record_video)
            recorder = DualViewVideoRecorder(env, video_path, fps=20.0)
            print(f"Recording 1.0x unedited dual-view video (20 FPS) -> {video_path}", flush=True)

        summary, episodes = run_evaluation(policy, env, seeds=seeds, mode=mode, recorder=recorder)

        if recorder is not None:
            recorder.write_summary_card(episodes, summary, duration_s=4.0)
            recorder.close()
            print(f"Saved video: {video_path}", flush=True)

        save_practice_style_outputs(mode_dir, summary, episodes, model_path=model_path, isolation=iso)
        print(
            f"\n[SUMMARY | {mode:11s}] Success={summary['success_count']}/{summary['num_episodes']} "
            f"({summary['success_rate']*100:.1f}%) | "
            f"Margin={summary['margin_mm_mean']:+.2f}mm (min {summary['margin_mm_min']:+.2f}) | "
            f"|yaw|={summary['final_abs_ym90_deg_mean']:.2f}° | "
            f"Time={summary['mean_success_time_s']:.2f}s | "
            f"Col={summary['abnormal_collision_count']}/{summary['num_episodes']} | "
            f"MonClr={summary['min_monitor_clear_mm_min']:.1f}mm",
            flush=True,
        )
        print(f"Saved outputs: {mode_dir / 'evaluation_summary.json'} & {mode_dir / 'evaluation_episodes.csv'}", flush=True)


if __name__ == "__main__":
    main()
