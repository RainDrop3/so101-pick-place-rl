"""Optimal 6-DOF Pick-and-Place reward module incorporating Phase 0 & Phase 1 physics findings.

Key design principles derived from Phase 0 probes (0-A, 0-B, 0-C) and Phase 1 pilot:
1. Continuous 4-corner boundary margin reward inside 50x50 mm target square (max +12.5 mm)
   + 4-fold symmetric yaw alignment cos(4*yaw) -> maximizes Sim-to-Real +-5 mm robustness.
2. Soft-drop & continuous closing shaping -> rewards gentle closing speed (<= 0.15 m/s)
   and non-dragging micro-open release with safe monitor_collision clearance (>= 25 mm).
3. Explicit floor/link/monitor collision & pre-grasp cube push penalties.
4. Action L2 / jerk smoothness regularization for real-world STS3215 servo stability.
5. Normalized O(1) reward scale so SAC critic_loss stays tightly bounded and converges fast.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_skill_step_reward(
    *,
    phase: int,
    action: np.ndarray,
    metrics: dict[str, Any],
) -> tuple[float, dict[str, float]]:
    """Compute step reward and diagnostic term breakdown for the 4-step 6D skill MDP.

    Returns (total_reward, terms_dict), scaled to O(1) per step for stable SAC critic learning.
    """
    a = np.asarray(action, dtype=np.float64)
    terms: dict[str, float] = {}

    # Smoothness / anti-drift regularization on every skill step
    terms["action_l2"] = -0.08 * float(np.mean(a * a))

    if phase == 0:
        # Step 0: 6D Pick Approach & Descend
        if not metrics.get("ik_ok", True):
            terms["ik_fail"] = -3.0
        else:
            dist_m = float(metrics.get("dist_eef_cube_m", 0.1))
            push_mm = float(metrics.get("pre_grasp_push_mm", 0.0))
            terms["reach"] = 0.40 if dist_m <= 0.035 else -0.40 * min(dist_m / 0.10, 1.0)
            terms["pre_grasp_push"] = -0.025 * min(push_mm, 25.0)
            terms["collision"] = -1.50 if metrics.get("abnormal_collision", False) else 0.0

    elif phase == 1:
        # Step 1: Continuous Gripper Close & Vertical Lift
        both_jaws = bool(metrics.get("both_jaws_after_close", False))
        lifted = bool(metrics.get("lifted_25mm", False))
        peak_spd = float(metrics.get("peak_close_speed_mps", 0.0))

        terms["grasp"] = 0.50 if both_jaws else -0.50
        terms["lift"] = 1.00 if lifted else -2.00
        # Reward gentle continuous close (Phase 0-B: 0.3s ramp ~0.125 m/s vs step 0.322 m/s)
        terms["close_gentleness"] = -0.40 * max(0.0, min(peak_spd - 0.15, 0.40))
        terms["collision"] = -1.50 if metrics.get("abnormal_collision", False) else 0.0

    elif phase == 2:
        # Step 2: 6D Transport (pitch 75->50, roll derot) & Lower to Soft-Drop Height
        held = bool(metrics.get("both_jaws_after_transport", False))
        dist_tgt_m = float(metrics.get("dist_cube_target_xy_m", 0.1))
        mon_clr_mm = float(metrics.get("min_monitor_clear_mm", 999.0))

        if held:
            terms["transport"] = 0.60 * float(np.exp(-15.0 * dist_tgt_m))
        else:
            terms["transport"] = -1.50
        # Keep safe clearance from monitor_collision (X=0.4249 m)
        terms["monitor_safety"] = (
            -1.00 * max(0.0, (25.0 - mon_clr_mm) / 25.0) if mon_clr_mm < 25.0 else 0.0
        )
        terms["collision"] = -1.50 if metrics.get("abnormal_collision", False) else 0.0

    elif phase == 3:
        # Step 3: Low-Altitude Soft-Drop Micro-Open, Retreat & Strict 2.0s Hold
        success = bool(metrics.get("is_success", False))
        margin_mm = float(metrics.get("margin_mm", -15.0))
        final_yaw_rad = float(metrics.get("final_yaw_rad", 0.0))
        elapsed_s = float(metrics.get("elapsed_time_s", 10.0))
        mon_clr_mm = float(metrics.get("min_monitor_clear_mm", 999.0))
        any_col = bool(metrics.get("abnormal_collision", False)) or bool(metrics.get("monitor_hit", False))

        terms["success_bonus"] = 4.00 if success else 0.0
        # Continuous 4-corner boundary margin reward (peaks at +12.5 mm -> +4.375)
        terms["corner_margin"] = 0.35 * float(np.clip(margin_mm, -15.0, 12.5))
        # Smooth 4-fold yaw alignment reward (+0.60 at 0 deg mod 90, -0.60 at 45 deg)
        terms["yaw_align_4fold"] = 0.60 * float(np.cos(4.0 * final_yaw_rad))
        terms["monitor_safety"] = (
            -1.00 * max(0.0, (25.0 - mon_clr_mm) / 25.0) if mon_clr_mm < 25.0 else 0.0
        )
        terms["collision"] = -2.00 if any_col else 0.0
        terms["time_efficiency"] = -0.04 * elapsed_s

    total = float(sum(terms.values()))
    return total, terms
