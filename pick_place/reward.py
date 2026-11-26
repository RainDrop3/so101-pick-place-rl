"""Reward scenarios (S1, S2, S3) for controlled comparison on Advanced Pick-and-Place.

All scenarios share the exact same environment, observation, action, and SAC setup:
- s1 (Naive Dense): Simple distance + lift + hold state sum (baseline).
- s2 (3-Stage Delta Progress): Potential-difference (delta) rewards gated by lift
  to eliminate lift-farming and pushing shortcuts.
- s3 (Monotonic Staged): Continuous monotone stage score S in [0, 6] with
  potential-difference shaping so every stage dominates the previous stage.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


RewardFn = Callable[..., tuple[float, dict[str, float]]]


def reward_s1_naive_dense(
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    action: np.ndarray,
    success: bool,
    failure: bool,
    env: Any = None,
) -> tuple[float, dict[str, float]]:
    """S1: Naive dense state-based reward (simple baseline)."""
    terms: dict[str, float] = {}
    terms["approach"] = -2.0 * after["dist_eef_cube"]
    terms["grasp"] = 0.50 if after["both_jaws"] else 0.0
    terms["lift"] = (
        5.0 * float(np.clip(after["cube_bottom_above"], 0.0, 0.05))
        if after["both_jaws"]
        else 0.0
    )
    terms["transport"] = (
        -3.0 * after["dist_cube_target_xy"] if after["has_lifted"] else 0.0
    )
    terms["hold"] = (
        1.0
        if (
            after["has_lifted"]
            and after["bottom_xy_inside"]
            and after["resting_on_floor"]
            and after["is_fully_released"]
        )
        else 0.0
    )
    terms["time_penalty"] = -0.02
    terms["action_penalty"] = -0.005 * float(np.sum(np.square(action)))
    terms["success_bonus"] = 50.0 if success else 0.0
    terms["failure_penalty"] = -10.0 if failure else 0.0
    return float(sum(terms.values())), terms


def reward_s2_delta_progress(
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    action: np.ndarray,
    success: bool,
    failure: bool,
    env: Any = None,
) -> tuple[float, dict[str, float]]:
    """S2: 3-stage delta-progress reward (blocks lift-farming and pushing)."""
    terms: dict[str, float] = {}

    # Stage 1: Reach & Grasp & Lift (before lift latch)
    if not after["has_lifted"]:
        terms["reach_delta"] = 12.0 * (before["dist_eef_cube"] - after["dist_eef_cube"])
        terms["grasp_contact"] = 0.15 if after["both_jaws"] else 0.0
        lift_b = float(np.clip(before["cube_bottom_above"], 0.0, 0.04))
        lift_a = float(np.clip(after["cube_bottom_above"], 0.0, 0.04))
        terms["lift_delta"] = 25.0 * (lift_a - lift_b) if after["both_jaws"] else 0.0
    else:
        terms["reach_delta"] = 0.0
        terms["grasp_contact"] = 0.0
        terms["lift_delta"] = 0.0

    # One-time milestone bonus when lift latches
    terms["lift_latch_bonus"] = (
        3.0 if (after["has_lifted"] and not before["has_lifted"]) else 0.0
    )

    # Stage 2: Transport & Lower (only when lifted)
    if after["has_lifted"] and not (after["bottom_xy_inside"] and after["resting_on_floor"]):
        terms["transport_delta"] = 20.0 * (
            before["dist_cube_target_xy"] - after["dist_cube_target_xy"]
        )
        if after["dist_cube_target_xy"] <= 0.03:
            z_b = max(0.0, before["cube_bottom_above"])
            z_a = max(0.0, after["cube_bottom_above"])
            terms["lower_delta"] = 12.0 * (z_b - z_a)
        else:
            terms["lower_delta"] = 0.0
    else:
        terms["transport_delta"] = 0.0
        terms["lower_delta"] = 0.0

    # Stage 3: Release, Retreat & Hold inside 50x50 mm target
    if after["has_lifted"] and after["bottom_xy_inside"] and after["resting_on_floor"]:
        sep_b = min(before["dist_eef_cube"], 0.06)
        sep_a = min(after["dist_eef_cube"], 0.06)
        terms["retreat_delta"] = (
            15.0 * (sep_a - sep_b) if not after["cube_touching_robot"] else 0.0
        )
        terms["release_hold"] = 0.40 if after["is_fully_released"] else 0.05
    else:
        terms["retreat_delta"] = 0.0
        terms["release_hold"] = 0.0

    # Penalize dropping cube outside target (lift latch reset)
    terms["lift_reset_penalty"] = (
        -3.0 if after["lift_reset_count"] > before["lift_reset_count"] else 0.0
    )
    terms["time_penalty"] = -0.02
    terms["action_penalty"] = -0.005 * float(np.sum(np.square(action)))
    terms["success_bonus"] = 50.0 if success else 0.0
    terms["failure_penalty"] = -10.0 if failure else 0.0
    return float(sum(terms.values())), terms


def _monotonic_stage_score(s: dict[str, Any]) -> float:
    """Compute monotone progress score S in [0, 6] across Pick-and-Place stages."""
    # Stage 5 [5, 6]: Lifted, inside target, resting, fully released -> holding
    if (
        s["has_lifted"]
        and s["bottom_xy_inside"]
        and s["resting_on_floor"]
        and s["is_fully_released"]
    ):
        return 5.0 + float(np.clip(s["hold_ratio"], 0.0, 1.0))

    # Stage 4 [4, 5): Lifted, inside target, resting -> open & retreat
    if s["has_lifted"] and s["bottom_xy_inside"] and s["resting_on_floor"]:
        open_prog = float(np.clip((s["gripper_qpos"] + 0.17) / 0.60, 0.0, 1.0))
        sep_prog = float(np.clip(s["dist_eef_cube"] / 0.045, 0.0, 1.0))
        return 4.0 + 0.45 * open_prog + 0.45 * sep_prog

    # Stage 3 [3, 4): Lifted and bottom XY inside target -> lower onto surface
    if s["has_lifted"] and s["bottom_xy_inside"]:
        lower_prog = float(np.exp(-25.0 * max(0.0, s["cube_bottom_above"])))
        return 3.0 + 0.90 * lower_prog

    # Stage 2 [2, 3): Lifted -> transport XY toward target (0.390, 0.000)
    if s["has_lifted"]:
        trans_prog = float(np.exp(-8.0 * s["dist_cube_target_xy"]))
        return 2.0 + 0.90 * trans_prog

    # Stage 1 [1, 2): Both jaws touching -> lift >= 25 mm
    if s["both_jaws"]:
        lift_prog = float(np.clip(s["cube_bottom_above"] / 0.030, 0.0, 1.0))
        return 1.0 + 0.90 * lift_prog

    # Stage 0 [0, 1): Reach cube
    return 0.90 * float(np.exp(-8.0 * s["dist_eef_cube"]))


def reward_s3_monotonic_staged(
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    action: np.ndarray,
    success: bool,
    failure: bool,
    env: Any = None,
) -> tuple[float, dict[str, float]]:
    """S3: Monotonic staged potential-difference reward (no stage cliffs/farming)."""
    s_before = _monotonic_stage_score(before)
    s_after = _monotonic_stage_score(after)
    terms: dict[str, float] = {
        "stage_delta": 12.0 * (s_after - s_before),
        "hold_bonus": (
            0.35
            if (
                after["has_lifted"]
                and after["bottom_xy_inside"]
                and after["resting_on_floor"]
                and after["is_fully_released"]
            )
            else 0.0
        ),
        "lift_reset_penalty": (
            -3.0 if after["lift_reset_count"] > before["lift_reset_count"] else 0.0
        ),
        "time_penalty": -0.02,
        "action_penalty": -0.005 * float(np.sum(np.square(action))),
        "success_bonus": 50.0 if success else 0.0,
        "failure_penalty": -10.0 if failure else 0.0,
    }
    return float(sum(terms.values())), terms


REWARD_SCENARIOS: dict[str, RewardFn] = {
    "s1": reward_s1_naive_dense,
    "s2": reward_s2_delta_progress,
    "s3": reward_s3_monotonic_staged,
}


def get_reward_function(name: str) -> RewardFn:
    key = name.strip().lower()
    if key not in REWARD_SCENARIOS:
        raise ValueError(
            f"Unknown reward scenario {name!r}; choose from {tuple(REWARD_SCENARIOS)}"
        )
    return REWARD_SCENARIOS[key]


# Default alias
pick_place_reward = reward_s2_delta_progress
