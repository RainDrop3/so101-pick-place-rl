"""Reward v1.0 (design doc §3.4): monotone potential Phi + one-shot milestones + CAPS smoothing.

Pure numpy; no mujoco. All coefficients come from ``cfg["reward"]`` except the
Phi stage formulas, which are fixed by the spec.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pure_rl.kinematics import TARGET_XY

STAGE_CAPS = (0.95, 1.90, 2.90, 3.90, 4.90, 6.00)

REWARD_TERM_KEYS = (
    "progress",
    "lift_bonus",
    "lift_lost",
    "quality_margin",
    "quality_yaw",
    "collision",
    "monitor",
    "push",
    "shield",
    "time",
    "smooth",
    "action_l2",
    "success",
    "out_of_workspace",
)


@dataclass(frozen=True)
class RewardState:
    """Ground-truth sim state at the END of a 10 Hz step (privileged info)."""

    has_lifted: bool
    resting_inside: bool
    fully_released: bool
    bottom_xy_inside: bool
    both_jaws: bool
    q_grip: float
    tcp: np.ndarray
    cube: np.ndarray
    h_bottom: float
    margin_mm: float
    cube_yaw: float
    ee_yaw: float
    hold_steps: int


@dataclass(frozen=True)
class StepEvents:
    is_success: bool
    out_of_workspace: bool
    lift_first: bool
    lift_lost: bool
    any_obstacle: bool
    min_monitor_clear_mm: float
    cube_xy_prev: np.ndarray
    cube_xy_next: np.ndarray
    shield_hard: bool
    shield_vel_scale: float
    action: np.ndarray
    prev_action: np.ndarray


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, float(x)))


def potential(s: RewardState) -> tuple[float, int]:
    """Progress score Phi(s) in [0, 6] and its stage (strict if/elif, Stage 5 -> 0)."""
    tcp = np.asarray(s.tcp, dtype=np.float64)
    cube = np.asarray(s.cube, dtype=np.float64)
    q = float(s.q_grip)
    h = float(s.h_bottom)

    if s.has_lifted and s.resting_inside and s.fully_released:
        d_xy = float(np.linalg.norm(tcp[:2] - cube[:2]))
        phi = (
            5.0
            + 0.40 * _clip01(d_xy / 0.090)
            + 0.60 * _clip01(s.hold_steps / 21.0)
        )
        return phi, 5
    if s.has_lifted and s.resting_inside:
        d3 = float(np.linalg.norm(tcp - cube))
        phi = (
            4.0
            + 0.55 * _clip01((q - 0.05) / 0.20)
            + 0.35 * (1.0 if q >= 0.20 else 0.0) * _clip01((d3 - 0.015) / 0.020)
        )
        return phi, 4
    if s.has_lifted and s.bottom_xy_inside:
        phi = (
            3.0
            + 0.70 * math.exp(-30.0 * max(0.0, h - 0.010))
            + 0.20 * _clip01(s.margin_mm / 12.5)
        )
        return phi, 3
    if s.has_lifted:
        d_tgt = float(np.linalg.norm(cube[:2] - np.asarray(TARGET_XY, dtype=np.float64)))
        phi = (
            2.0
            + 0.65 * math.exp(-10.0 * d_tgt)
            + 0.25 * (1.0 + math.cos(4.0 * s.cube_yaw)) / 2.0
        )
        return phi, 2
    if s.both_jaws:
        phi = 1.0 + 0.90 * _clip01(h / 0.030)
        return phi, 1
    d3 = float(np.linalg.norm(tcp - cube))
    phi = (
        0.55 * math.exp(-8.0 * d3)
        + 0.25 * (1.0 + math.cos(4.0 * (s.ee_yaw - s.cube_yaw))) / 2.0
        + 0.15 * (1.0 if (q > 0.35 or d3 < 0.030) else 0.0)
    )
    return phi, 0


def compute_reward(
    phi_prev: float,
    s_next: RewardState,
    ev: StepEvents,
    cfg_reward: dict,
) -> tuple[float, dict[str, float], float, int]:
    """Return (reward, terms, phi_next, stage_next).

    ``phi_next`` is the real Phi(s_next) (caller stores it); the progress term
    uses Phi_eff = 0 on out-of-workspace termination.
    """
    c = cfg_reward
    phi_next, stage_next = potential(s_next)
    phi_eff = 0.0 if ev.out_of_workspace else phi_next

    terms = {k: 0.0 for k in REWARD_TERM_KEYS}
    terms["progress"] = float(c["k_progress"]) * (float(c["gamma"]) * phi_eff - float(phi_prev))

    if ev.lift_first:
        terms["lift_bonus"] = float(c["lift_bonus"])
    if ev.lift_lost:
        terms["lift_lost"] = float(c["lift_lost_penalty"])

    if ev.is_success:
        cap = float(c["quality_margin_cap_mm"])
        terms["quality_margin"] = float(c["quality_margin_w"]) * min(cap, max(0.0, float(s_next.margin_mm)))
        terms["quality_yaw"] = float(c["quality_yaw_w"]) * math.cos(4.0 * float(s_next.cube_yaw))
        terms["success"] = float(c["success_bonus"])

    if ev.any_obstacle:
        terms["collision"] = float(c["collision"])

    clr = float(ev.min_monitor_clear_mm)
    clr_thr = float(c["monitor_clear_mm"])
    if clr < clr_thr:
        terms["monitor"] = float(c["monitor_w"]) * (clr_thr - clr) / clr_thr

    if (not s_next.has_lifted) and (not s_next.both_jaws):
        move_mm = float(
            np.linalg.norm(np.asarray(ev.cube_xy_next, dtype=np.float64) - np.asarray(ev.cube_xy_prev, dtype=np.float64))
        ) * 1000.0
        terms["push"] = float(c["push_w"]) * max(0.0, move_mm - float(c["push_deadzone_mm"]))

    terms["shield"] = float(c["shield_hard"]) * (1.0 if ev.shield_hard else 0.0) + float(c["shield_vel"]) * (
        1.0 - float(ev.shield_vel_scale)
    )

    terms["time"] = float(c["time"])

    a = np.asarray(ev.action, dtype=np.float64)
    a_prev = np.asarray(ev.prev_action, dtype=np.float64)
    terms["smooth"] = float(c["smooth_w"]) * float(np.sum((a - a_prev) ** 2))
    terms["action_l2"] = float(c["action_l2_w"]) * float(np.sum(a**2))

    if ev.out_of_workspace:
        terms["out_of_workspace"] = float(c["out_of_workspace"])

    terms = {k: float(v) for k, v in terms.items()}
    total = float(sum(terms.values()))
    return total, terms, float(phi_next), int(stage_next)
