"""Unit tests for pure_rl.reward (design doc §3.4)."""

from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import pytest

from pure_rl.kinematics import TARGET_XY
from pure_rl.reward import (
    REWARD_TERM_KEYS,
    STAGE_CAPS,
    RewardState,
    StepEvents,
    compute_reward,
    potential,
)

CUBE = np.array([0.30, 0.05, 0.015])


def make_state(**kw) -> RewardState:
    base = dict(
        has_lifted=False,
        resting_inside=False,
        fully_released=False,
        bottom_xy_inside=False,
        both_jaws=False,
        q_grip=0.0,
        tcp=CUBE + np.array([0.2, 0.0, 0.0]),
        cube=CUBE.copy(),
        h_bottom=0.0,
        margin_mm=0.0,
        cube_yaw=0.0,
        ee_yaw=0.0,
        hold_steps=0,
    )
    base.update(kw)
    return RewardState(**base)


def make_events(**kw) -> StepEvents:
    base = dict(
        is_success=False,
        out_of_workspace=False,
        lift_first=False,
        lift_lost=False,
        any_obstacle=False,
        min_monitor_clear_mm=100.0,
        cube_xy_prev=CUBE[:2].copy(),
        cube_xy_next=CUBE[:2].copy(),
        shield_hard=False,
        shield_vel_scale=1.0,
        action=np.zeros(6),
        prev_action=np.zeros(6),
    )
    base.update(kw)
    return StepEvents(**base)


def stage_state(stage: int, best: bool) -> RewardState:
    """Stage `stage` state at its maximum (best=True) or minimum (best=False) potential."""
    tgt = np.array([TARGET_XY[0], TARGET_XY[1], 0.015])
    far = np.array([5.0, 5.0, 5.0])  # large offset => saturated/zero exp terms
    if stage == 0:
        if best:
            return make_state(tcp=CUBE.copy(), q_grip=0.5, ee_yaw=0.3, cube_yaw=0.3)
        return make_state(tcp=CUBE + far, q_grip=0.0, ee_yaw=math.pi / 4, cube_yaw=0.0)
    if stage == 1:
        return make_state(both_jaws=True, h_bottom=0.05 if best else 0.0)
    if stage == 2:
        if best:
            return make_state(has_lifted=True, cube=tgt, tcp=tgt + 0.1, cube_yaw=0.0)
        return make_state(has_lifted=True, cube=CUBE + far, tcp=CUBE + far, cube_yaw=math.pi / 4)
    if stage == 3:
        base = dict(has_lifted=True, bottom_xy_inside=True)
        if best:
            return make_state(**base, h_bottom=0.005, margin_mm=20.0)
        return make_state(**base, h_bottom=10.0, margin_mm=0.0)
    if stage == 4:
        base = dict(has_lifted=True, resting_inside=True, bottom_xy_inside=True)
        if best:
            return make_state(**base, q_grip=0.4, tcp=CUBE + np.array([0.05, 0, 0]))
        return make_state(**base, q_grip=0.0, tcp=CUBE.copy())
    if stage == 5:
        base = dict(has_lifted=True, resting_inside=True, bottom_xy_inside=True, fully_released=True, q_grip=0.4)
        if best:
            return make_state(**base, tcp=CUBE + np.array([0.2, 0, 0.1]), hold_steps=40)
        return make_state(**base, tcp=CUBE.copy(), hold_steps=0)
    raise ValueError(stage)


# ---------------------------------------------------------------- potential


@pytest.mark.parametrize("stage", range(6))
def test_stage_cap_is_reached_at_maximum(stage):
    phi, st = potential(stage_state(stage, best=True))
    assert st == stage
    assert phi == pytest.approx(STAGE_CAPS[stage], abs=1e-9)


@pytest.mark.parametrize("stage", range(6))
def test_stage_minimum_not_below_previous_cap(stage):
    phi, st = potential(stage_state(stage, best=False))
    assert st == stage
    if stage == 0:
        assert phi >= 0.0
    else:
        assert phi >= STAGE_CAPS[stage - 1]
        assert phi >= float(stage)  # stage s lives in [s, ...]
    assert phi <= STAGE_CAPS[stage] + 1e-12


def test_stage_minima_exact_values():
    assert potential(stage_state(5, best=False))[0] == pytest.approx(5.0)
    assert potential(stage_state(4, best=False))[0] == pytest.approx(4.0)
    assert potential(stage_state(1, best=False))[0] == pytest.approx(1.0)


def test_stage5_min_above_stage4_cap():
    assert potential(stage_state(5, best=False))[0] > STAGE_CAPS[4]


def test_priority_stage5_overrides_lower_flags():
    s = make_state(
        has_lifted=True,
        resting_inside=True,
        fully_released=True,
        bottom_xy_inside=True,
        both_jaws=True,
        q_grip=0.4,
        tcp=CUBE + np.array([0.1, 0, 0]),
        hold_steps=10,
    )
    phi, st = potential(s)
    assert st == 5
    assert 5.0 <= phi <= 6.0
    # dropping fully_released falls to stage 4, dropping resting_inside to stage 3, ...
    assert potential(replace(s, fully_released=False))[1] == 4
    assert potential(replace(s, fully_released=False, resting_inside=False))[1] == 3
    assert potential(replace(s, fully_released=False, resting_inside=False, bottom_xy_inside=False))[1] == 2
    assert potential(replace(s, has_lifted=False, fully_released=False, resting_inside=False, bottom_xy_inside=False))[1] == 1
    assert potential(replace(s, has_lifted=False, both_jaws=False, fully_released=False, resting_inside=False, bottom_xy_inside=False))[1] == 0


def test_stage0_near_close_bonus_and_gradient():
    # d3 < 0.030: bonus applies even with q_grip small; > 0.030 and q <= 0.35: no bonus
    near = make_state(tcp=CUBE + np.array([0.02, 0, 0]), q_grip=0.0)
    far = make_state(tcp=CUBE + np.array([0.04, 0, 0]), q_grip=0.0)
    d_near = 0.55 * math.exp(-8 * 0.02) + 0.25 + 0.15
    d_far = 0.55 * math.exp(-8 * 0.04) + 0.25
    assert potential(near)[0] == pytest.approx(d_near)
    assert potential(far)[0] == pytest.approx(d_far)


def test_stage4_requires_open_before_separation_credit():
    base = dict(has_lifted=True, resting_inside=True)
    s = make_state(**base, q_grip=0.10, tcp=CUBE + np.array([0.1, 0, 0]))
    assert potential(s)[0] == pytest.approx(4.0 + 0.55 * 0.25)  # q < 0.20: no separation term
    s2 = make_state(**base, q_grip=0.25, tcp=CUBE + np.array([0.025, 0, 0]))
    assert potential(s2)[0] == pytest.approx(4.0 + 0.55 * 1.0 + 0.35 * 0.5)


# ------------------------------------------------------------------- reward


def test_all_term_keys_and_total(cfg):
    c = cfg["reward"]
    s = stage_state(0, best=False)
    ev = make_events(
        any_obstacle=True,
        min_monitor_clear_mm=10.0,
        shield_hard=True,
        shield_vel_scale=0.5,
        action=np.full(6, 0.5),
        prev_action=np.zeros(6),
    )
    r, terms, phi_next, stage = compute_reward(0.2, s, ev, c)
    assert set(terms) == set(REWARD_TERM_KEYS)
    assert all(type(v) is float for v in terms.values())
    assert type(r) is float
    assert r == pytest.approx(sum(terms.values()))
    assert (phi_next, stage) == potential(s)
    assert terms["collision"] == c["collision"]
    assert terms["monitor"] == pytest.approx(c["monitor_w"] * (25.0 - 10.0) / 25.0)
    assert terms["shield"] == pytest.approx(c["shield_hard"] + c["shield_vel"] * 0.5)
    assert terms["time"] == c["time"]
    assert terms["smooth"] == pytest.approx(c["smooth_w"] * 6 * 0.25)
    assert terms["action_l2"] == pytest.approx(c["action_l2_w"] * 6 * 0.25)


def test_monitor_not_penalised_at_or_above_threshold(cfg):
    s = stage_state(0, best=False)
    r, terms, _, _ = compute_reward(0.0, s, make_events(min_monitor_clear_mm=25.0), cfg["reward"])
    assert terms["monitor"] == 0.0


def test_idle_penalty(cfg):
    c = cfg["reward"]
    for stage in range(6):
        s = stage_state(stage, best=True)
        phi, _ = potential(s)
        _, terms, _, _ = compute_reward(phi, s, make_events(), c)
        expected = -c["k_progress"] * (1.0 - c["gamma"]) * phi
        assert terms["progress"] == pytest.approx(expected)
        assert terms["progress"] < 0.0


def test_out_of_workspace_uses_zero_phi_and_terminal(cfg):
    c = cfg["reward"]
    s = stage_state(2, best=True)
    phi_real, stage = potential(s)
    phi_prev = 2.5
    r, terms, phi_next, st = compute_reward(phi_prev, s, make_events(out_of_workspace=True), c)
    assert terms["progress"] == pytest.approx(c["k_progress"] * (0.0 - phi_prev))
    assert terms["out_of_workspace"] == c["out_of_workspace"] == -2.0
    assert phi_next == pytest.approx(phi_real)  # real Phi is returned for the caller
    assert st == stage
    _, terms2, _, _ = compute_reward(phi_prev, s, make_events(), c)
    assert terms2["out_of_workspace"] == 0.0


def test_success_bonus_and_quality(cfg):
    c = cfg["reward"]
    s = stage_state(5, best=True)
    s = replace(s, margin_mm=8.0, cube_yaw=0.0)
    r, terms, _, _ = compute_reward(5.9, s, make_events(is_success=True), c)
    assert terms["success"] == 15.0
    assert terms["quality_margin"] == pytest.approx(0.20 * 8.0)
    assert terms["quality_yaw"] == pytest.approx(0.80)
    # cap on margin
    s2 = replace(s, margin_mm=40.0)
    _, t2, _, _ = compute_reward(5.9, s2, make_events(is_success=True), c)
    assert t2["quality_margin"] == pytest.approx(0.20 * 12.5)
    # negative margin clipped to 0
    s3 = replace(s, margin_mm=-3.0)
    _, t3, _, _ = compute_reward(5.9, s3, make_events(is_success=True), c)
    assert t3["quality_margin"] == 0.0
    # yaw = 45 deg => cos(pi) = -1
    s4 = replace(s, cube_yaw=math.pi / 4)
    _, t4, _, _ = compute_reward(5.9, s4, make_events(is_success=True), c)
    assert t4["quality_yaw"] == pytest.approx(-0.80)


def test_quality_and_success_not_paid_without_success(cfg):
    s = replace(stage_state(5, best=True), margin_mm=10.0, cube_yaw=0.0)
    _, terms, _, _ = compute_reward(5.9, s, make_events(is_success=False), cfg["reward"])
    assert terms["success"] == 0.0
    assert terms["quality_margin"] == 0.0
    assert terms["quality_yaw"] == 0.0


def test_lift_milestones(cfg):
    c = cfg["reward"]
    s = stage_state(2, best=False)
    _, t, _, _ = compute_reward(1.0, s, make_events(lift_first=True), c)
    assert t["lift_bonus"] == 2.0 and t["lift_lost"] == 0.0
    _, t, _, _ = compute_reward(1.0, s, make_events(lift_lost=True), c)
    assert t["lift_lost"] == -3.0 and t["lift_bonus"] == 0.0
    _, t, _, _ = compute_reward(1.0, s, make_events(), c)
    assert t["lift_lost"] == 0.0 and t["lift_bonus"] == 0.0


def _push_ev(dist_mm):
    nxt = CUBE[:2] + np.array([dist_mm / 1000.0, 0.0])
    return make_events(cube_xy_next=nxt)


def test_push_penalty_only_when_unlifted_and_not_gripped(cfg):
    c = cfg["reward"]
    s0 = make_state()  # not lifted, no jaws
    _, t, _, _ = compute_reward(0.0, s0, _push_ev(3.0), c)
    assert t["push"] == pytest.approx(-0.03 * (3.0 - 0.5))
    # both_jaws => no push penalty
    _, t, _, _ = compute_reward(0.0, make_state(both_jaws=True), _push_ev(3.0), c)
    assert t["push"] == 0.0
    # lifted => no push penalty
    _, t, _, _ = compute_reward(0.0, make_state(has_lifted=True), _push_ev(3.0), c)
    assert t["push"] == 0.0


def test_push_deadzone(cfg):
    c = cfg["reward"]
    s0 = make_state()
    for d in (0.0, 0.3, 0.5):
        _, t, _, _ = compute_reward(0.0, s0, _push_ev(d), c)
        assert t["push"] == pytest.approx(0.0, abs=1e-12)
    _, t, _, _ = compute_reward(0.0, s0, _push_ev(0.6), c)
    assert t["push"] == pytest.approx(-0.03 * 0.1)


def test_progress_telescopes_with_gamma_one(cfg):
    c = copy.deepcopy(cfg["reward"])
    c["gamma"] = 1.0
    # monotone sequence across all stages
    seq = [stage_state(0, False), stage_state(0, True), stage_state(1, False), stage_state(1, True)]
    seq += [stage_state(2, True), stage_state(3, False), stage_state(3, True)]
    seq += [stage_state(4, False), stage_state(4, True), stage_state(5, False), stage_state(5, True)]
    phis = [potential(s)[0] for s in seq]
    phi_prev = phis[0]
    total = 0.0
    for s in seq[1:]:
        _, terms, phi_next, _ = compute_reward(phi_prev, s, make_events(), c)
        total += terms["progress"]
        phi_prev = phi_next
    assert total == pytest.approx(c["k_progress"] * (phis[-1] - phis[0]))


def test_progress_discounted_closed_form(cfg):
    c = cfg["reward"]
    s_a, s_b = stage_state(1, True), stage_state(2, True)
    pa, pb = potential(s_a)[0], potential(s_b)[0]
    _, t, _, _ = compute_reward(pa, s_b, make_events(), c)
    assert t["progress"] == pytest.approx(c["k_progress"] * (c["gamma"] * pb - pa))
