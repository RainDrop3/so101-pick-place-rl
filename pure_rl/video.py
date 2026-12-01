"""Dual-view submission video recorder (1.0x real time, 20 fps, no editing inside a trial).

Left view : fixed external 3/4 camera (shows ready pose, lift height, release, final placement)
Right view: scene camera "top_view"
HUD bar   : trial / seed / sim time / spawn and stage / lift / margin / hold / lifted.

Frames are produced from the env's 2 ms substep hook: one frame every 0.05 s of simulated time
(25 substeps), i.e. exactly 1.0x speed at 20 fps.  Result banners and the final summary card are
held for a few seconds *between* trials only (allowed by TERM_PROJECT section 1.4).

On Linux/WSL2 set MUJOCO_GL=egl before importing mujoco (evaluate.py's CLI does this).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

FPS = 20.0
CAM_W = 640
CAM_H = 480
HUD_H = 64
TIME_LIMIT_S = 30.0
HOLD_REQUIRED_S = 2.0
STEP_DT = 0.10

_WHITE = (245, 245, 245)
_PASS = (60, 220, 100)
_FAIL = (70, 80, 240)


def make_external_camera():
    import mujoco

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.31, 0.0, 0.08]
    cam.distance = 0.72
    cam.azimuth = 140.0
    cam.elevation = -28.0
    return cam


class DualViewRecorder:
    """Writes an mp4 (mp4v) of external 3/4 view | top_view with a HUD bar on top."""

    def __init__(self, env: Any, out_path: str | Path, fps: float = FPS) -> None:
        import cv2
        import mujoco

        self._cv2 = cv2
        self.env = env
        self.out_path = Path(out_path)
        self.fps = float(fps)
        self.hud_h = HUD_H
        self.cam_w = CAM_W
        self.cam_h = CAM_H
        self.frame_w = CAM_W * 2
        self.frame_h = CAM_H + HUD_H
        # 0.05 s of sim time per frame -> 25 substeps at 2 ms (exactly 1.0x speed at 20 fps)
        self.frame_substeps = max(1, int(round((1.0 / self.fps) / float(env.model.opt.timestep))))

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (self.frame_w, self.frame_h))
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter at {self.out_path}")

        self.renderer = mujoco.Renderer(env.model, height=CAM_H, width=CAM_W)
        self.ext_cam = make_external_camera()

        self.trial_idx = 1
        self.n_trials = 1
        self.seed = 0
        self.stage = 0
        self.n_frames = 0
        self._counter = 0
        self._last_frame: Optional[np.ndarray] = None
        self._closed = False
        env.set_substep_hook(self.on_substep)

    # ------------------------------------------------------------------ trial control
    def start_trial(self, trial_idx: int, n_trials: int, seed: int, info: Optional[dict] = None) -> None:
        """Call right after env.reset(): resets the cadence counter and writes the t = 0 frame."""
        self.trial_idx = int(trial_idx)
        self.n_trials = int(n_trials)
        self.seed = int(seed)
        self.stage = int((info or {}).get("stage", 0))
        self._counter = 0
        self._write_frame()

    def update_info(self, info: dict) -> None:
        self.stage = int(info.get("stage", self.stage))

    def on_substep(self, _env: Any = None) -> None:
        self._counter += 1
        if self._counter % self.frame_substeps == 0:
            self._write_frame()

    # ------------------------------------------------------------------ rendering
    def _render_body(self) -> np.ndarray:
        cv2 = self._cv2
        data = self.env.data
        self.renderer.update_scene(data, camera=self.ext_cam)
        left = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        self.renderer.update_scene(data, camera="top_view")
        right = cv2.cvtColor(self.renderer.render(), cv2.COLOR_RGB2BGR)
        for img, label, w in ((left, "EXTERNAL VIEW", 190), (right, "TOP VIEW", 132)):
            cv2.rectangle(img, (8, 8), (w, 34), (20, 20, 20), -1)
            cv2.putText(img, label, (16, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 230, 230), 1, cv2.LINE_AA)
        body = np.concatenate([left, right], axis=1)
        body[:, self.cam_w - 1 : self.cam_w + 1] = (60, 60, 60)
        return body

    def _hud(self) -> np.ndarray:
        cv2 = self._cv2
        env = self.env
        hud = np.full((self.hud_h, self.frame_w, 3), 24, dtype=np.uint8)
        t_s = float(env.data.time)
        lift_mm = float(env.mon.cube_bottom_above_surface(env.data)) * 1000.0
        margin_mm = float(env.mon.target_margin_mm(env.data))
        hold_steps = int(env.judge.hold_steps)
        hold_s = max(0, hold_steps - 1) * STEP_DT
        lifted = "yes" if bool(env.judge.has_lifted) else "no"
        sx, sy, syaw = env.spawn
        line1 = (
            f"Trial {self.trial_idx}/{self.n_trials}  |  Seed {self.seed}  |  "
            f"Sim time {t_s:05.2f} s / {TIME_LIMIT_S:.2f} s  |  "
            f"Spawn ({sx:.3f}, {sy:+.3f}, {np.degrees(syaw):+6.1f} deg)"
        )
        line2 = (
            f"Stage {self.stage}  |  Lift {lift_mm:+6.1f} mm  |  Margin {margin_mm:+6.1f} mm  |  "
            f"Hold {hold_s:4.2f} / {HOLD_REQUIRED_S:.2f} s  |  Lifted {lifted}"
        )
        cv2.putText(hud, line1, (16, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, _WHITE, 2, cv2.LINE_AA)
        cv2.putText(hud, line2, (16, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 225, 255), 1, cv2.LINE_AA)
        return hud

    def _write_frame(self, banner: Optional[str] = None, color: tuple[int, int, int] = _PASS) -> None:
        cv2 = self._cv2
        frame = np.vstack([self._hud(), self._render_body()])
        if banner:
            x0, x1 = self.frame_w // 2 - 420, self.frame_w // 2 + 420
            y0, y1 = self.frame_h - 70, self.frame_h - 18
            cv2.rectangle(frame, (x0, y0), (x1, y1), (20, 20, 20), -1)
            cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
            cv2.putText(frame, banner, (x0 + 16, y1 - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        self._last_frame = frame
        self.writer.write(frame)
        self.n_frames += 1

    # ------------------------------------------------------------------ between-trial / final cards
    def finish_trial(self, row: dict[str, Any], hold_s: float = 1.0) -> None:
        """Result banner held ~1 s (between-trial gap; the trial itself is never altered)."""
        ok = bool(row["is_success"])
        tag = "SUCCESS" if ok else f"FAIL ({row['termination_reason']})"
        banner = (
            f"Trial {row['trial']} / Seed {row['seed']}: {tag} | "
            f"margin {row['margin_mm']:+.2f} mm | {row['elapsed_s']:.2f} s"
        )
        self._write_frame(banner=banner, color=_PASS if ok else _FAIL)
        assert self._last_frame is not None
        for _ in range(max(1, int(round(hold_s * self.fps))) - 1):
            self.writer.write(self._last_frame)
            self.n_frames += 1

    def write_summary_card(self, rows: list[dict[str, Any]], policy_name: str, duration_s: float = 4.0) -> None:
        cv2 = self._cv2
        card = np.full((self.frame_h, self.frame_w, 3), 22, dtype=np.uint8)
        n = len(rows)
        n_ok = sum(bool(r["is_success"]) for r in rows)
        n_rule = sum(bool(r.get("is_success_rule", r["is_success"])) for r in rows)
        rate = 100.0 * n_ok / max(1, n)
        rate_rule = 100.0 * n_rule / max(1, n)
        cv2.putText(
            card, f"FINAL EVALUATION  -  Success {n_ok}/{n} ({rate:.1f}%)", (40, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 235, 130), 2, cv2.LINE_AA,
        )
        sub = (
            f"Policy: {policy_name} (10 Hz SAC, 66D actor)  |  "
            f"is_success {n_ok}/{n} ({rate:.1f}%)  |  is_success_rule {n_rule}/{n} ({rate_rule:.1f}%)"
        )
        cv2.putText(card, sub, (40, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (200, 220, 240), 1, cv2.LINE_AA)
        cv2.line(card, (40, 102), (self.frame_w - 40, 102), (90, 90, 90), 1)
        xs = (40, 130, 220, 520, 620, 800, 940)
        heads = ("Trial", "Seed", "Spawn (x, y, yaw)", "Result", "Reason", "Margin", "Time")
        for x, h in zip(xs, heads):
            cv2.putText(card, h, (x, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (235, 235, 160), 1, cv2.LINE_AA)
        y = 160
        step_y = min(32, max(20, (self.frame_h - 190) // max(1, min(n, 12))))
        for r in rows[:12]:
            ok = bool(r["is_success"])
            col = (90, 235, 130) if ok else (80, 90, 245)
            cells = (
                f"#{r['trial']}", f"{r['seed']}",
                f"({r['spawn_x']:.3f}, {r['spawn_y']:+.3f}, {r['spawn_yaw_deg']:+.1f} deg)",
                "PASS" if ok else "FAIL", str(r["termination_reason"]),
                f"{r['margin_mm']:+.2f} mm", f"{r['elapsed_s']:.2f} s",
            )
            for x, c in zip(xs, cells):
                cv2.putText(card, c, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 1, cv2.LINE_AA)
            y += step_y
        for _ in range(max(1, int(round(duration_s * self.fps)))):
            self.writer.write(card)
            self.n_frames += 1

    # ------------------------------------------------------------------ teardown
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.env.set_substep_hook(None)
        except Exception:
            pass
        self.writer.release()
        self.renderer.close()
