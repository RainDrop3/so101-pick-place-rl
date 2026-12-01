"""SuccessJudge tests (pure synthetic metrics, no physics)."""

from __future__ import annotations

import pytest

from pure_rl.judge import StepEndMetrics, SuccessJudge

CFG = {
    "lift_height_m": 0.025,
    "lift_streak_steps": 2,
    "push_reset_height_m": 0.002,
    "hold_steps": 21,
    "release_grip_rad": 0.25,
    "release_sep_m": 0.035,
    "retreat_xy_m": 0.090,
}

C0 = dict(fixed=False, moving=False, robot_cube=False, cube_floor=False,
          robot_floor=False, robot_obstacle=False, monitor_hit=False)


def metrics(**kw):
    base = dict(both_jaws=False, h_bottom=0.0005, margin_mm=12.0, resting_on_floor=True,
                q_grip=0.40, d3_tcp_cube=0.12, dxy_tcp_cube=0.12, time_s=10.0)
    base.update(kw)
    return StepEndMetrics(**base)


def lifted_metrics(**kw):
    return metrics(both_jaws=True, h_bottom=0.05, resting_on_floor=False, **kw)


def step(j, m, c=None, push_check=None):
    j.begin_step()
    j.on_substep(C0 if c is None else c, push_check)
    return j.on_step_end(m)


def lift(j):
    r1 = step(j, lifted_metrics())
    r2 = step(j, lifted_metrics())
    return r1, r2


@pytest.fixture
def judge():
    return SuccessJudge(CFG, 30.0)


def test_push_only_never_succeeds(judge):
    for _ in range(40):
        r = step(judge, metrics())
    assert not r.has_lifted and not r.is_success and not r.is_success_rule
    assert r.hold_steps == 0 and r.hold_steps_rule == 0


def test_lift_needs_two_consecutive_steps(judge):
    r = step(judge, lifted_metrics())
    assert not r.has_lifted and not r.lift_first
    r = step(judge, metrics())               # streak broken
    r = step(judge, lifted_metrics())
    assert not r.has_lifted
    r = step(judge, lifted_metrics())
    assert r.has_lifted and r.lift_first


def test_lift_requires_both_jaws_and_height(judge):
    for _ in range(3):
        r = step(judge, metrics(both_jaws=False, h_bottom=0.05))
    assert not r.has_lifted
    for _ in range(3):
        r = step(judge, metrics(both_jaws=True, h_bottom=0.02))
    assert not r.has_lifted


def test_lift_first_fires_once_even_after_loss(judge):
    r1, r2 = lift(judge)
    assert r2.lift_first and not r1.lift_first
    r = step(judge, lifted_metrics())
    assert r.has_lifted and not r.lift_first
    # push/drag reset
    r = step(judge, metrics(), c=dict(C0, cube_floor=True), push_check=lambda: (0.001, False))
    assert r.lift_lost and not r.has_lifted
    # re-lift
    r1, r2 = lift(judge)
    assert r2.has_lifted and not r2.lift_first and not r1.lift_first


def test_push_reset_outside_target(judge):
    lift(judge)
    assert judge.has_lifted
    judge.begin_step()
    judge.on_substep(dict(C0, cube_floor=True), lambda: (0.001, False))
    assert not judge.has_lifted
    r = judge.on_step_end(metrics())
    assert r.lift_lost and r.lift_reset_count == 1 and judge.lift_reset_count == 1
    # lift_lost flag is per-step
    r = step(judge, metrics())
    assert not r.lift_lost and r.lift_reset_count == 1


def test_push_reset_not_triggered_inside_target(judge):
    lift(judge)
    judge.begin_step()
    judge.on_substep(dict(C0, cube_floor=True), lambda: (0.001, True))
    r = judge.on_step_end(metrics())
    assert r.has_lifted and not r.lift_lost and r.lift_reset_count == 0


def test_push_check_lazy(judge):
    calls = []

    def pc():
        calls.append(1)
        return 0.001, False

    # not lifted yet -> never called
    step(judge, metrics(), c=dict(C0, cube_floor=True), push_check=pc)
    lift(judge)
    # lifted but no floor contact -> never called
    step(judge, lifted_metrics(), c=C0, push_check=pc)
    assert calls == []
    # high above the floor -> called, no reset
    judge.begin_step()
    judge.on_substep(dict(C0, cube_floor=True), lambda: (0.01, False))
    assert judge.has_lifted


def test_unreleased_gripper_blocks_success(judge):
    lift(judge)
    for _ in range(30):
        r = step(judge, metrics(q_grip=0.24))
    assert not r.fully_released and not r.is_success and not r.is_success_rule


def test_robot_cube_contact_in_any_substep_blocks_release(judge):
    lift(judge)
    judge.begin_step()
    judge.on_substep(dict(C0, robot_cube=True))
    for _ in range(49):
        judge.on_substep(C0)
    r = judge.on_step_end(metrics())
    assert r.any_robot_cube and not r.fully_released and r.hold_steps == 0
    # next clean step is released again
    r = step(judge, metrics())
    assert not r.any_robot_cube and r.fully_released and r.hold_steps == 1


def test_tcp_separation_required(judge):
    lift(judge)
    r = step(judge, metrics(d3_tcp_cube=0.034))
    assert not r.fully_released
    r = step(judge, metrics(d3_tcp_cube=0.035))
    assert r.fully_released


def test_retreat_threshold_rule_vs_strict(judge):
    lift(judge)
    for _ in range(21):
        r = step(judge, metrics(dxy_tcp_cube=0.089))
    assert not r.retreated and not r.is_success and r.is_success_rule
    assert r.hold_steps == 0 and r.hold_steps_rule == 21

    j2 = SuccessJudge(CFG, 30.0)
    lift(j2)
    for _ in range(21):
        r = step(j2, metrics(dxy_tcp_cube=0.090))
    assert r.retreated and r.is_success and r.is_success_rule


def test_hold_20_no_success_21_success(judge):
    lift(judge)
    for i in range(1, 21):
        r = step(judge, metrics())
        assert not r.is_success and r.hold_steps == i
    r = step(judge, metrics())
    assert r.hold_steps == 21 and r.is_success and r.is_success_rule
    assert judge.hold_steps == 21 and judge.hold_steps_rule == 21


def test_hold_resets_on_interruption(judge):
    lift(judge)
    for _ in range(15):
        step(judge, metrics())
    r = step(judge, metrics(margin_mm=-1.0))     # partly outside the target
    assert not r.resting_inside and r.hold_steps == 0
    for _ in range(20):
        r = step(judge, metrics())
    assert not r.is_success
    r = step(judge, metrics())
    assert r.is_success


def test_resting_requires_floor_contact(judge):
    lift(judge)
    r = step(judge, metrics(resting_on_floor=False))
    assert not r.resting_inside and r.hold_steps == 0


def test_time_limit(judge):
    lift(judge)
    for _ in range(20):
        step(judge, metrics())
    r = step(judge, metrics(time_s=30.05))
    assert r.hold_steps == 21 and not r.is_success and not r.is_success_rule
    j2 = SuccessJudge(CFG, 30.0)
    lift(j2)
    for _ in range(20):
        step(j2, metrics())
    r = step(j2, metrics(time_s=30.0))
    assert r.is_success


def test_reset_has_lifted_true_no_lift_first(judge):
    judge.reset(has_lifted=True)
    assert judge.has_lifted
    for _ in range(4):
        r = step(judge, lifted_metrics())
        assert not r.lift_first and r.has_lifted
    # loss and re-lift still never fires lift_first
    step(judge, metrics(), c=dict(C0, cube_floor=True), push_check=lambda: (0.001, False))
    assert not judge.has_lifted
    r1, r2 = lift(judge)
    assert r2.has_lifted and not r1.lift_first and not r2.lift_first


def test_reset_clears_state(judge):
    lift(judge)
    for _ in range(5):
        step(judge, metrics())
    step(judge, metrics(), c=dict(C0, cube_floor=True), push_check=lambda: (0.001, False))
    judge.reset()
    assert not judge.has_lifted
    assert judge.hold_steps == 0 and judge.hold_steps_rule == 0 and judge.lift_reset_count == 0
    r1, r2 = lift(judge)
    assert r2.lift_first


def test_contact_flags_accumulate(judge):
    judge.begin_step()
    judge.on_substep(dict(C0, robot_obstacle=True))
    judge.on_substep(dict(C0, robot_floor=True))
    judge.on_substep(dict(C0, monitor_hit=True))
    r = judge.on_step_end(metrics())
    assert r.any_obstacle and r.any_floor and r.any_monitor_hit and not r.any_robot_cube
    judge.begin_step()
    r = judge.on_step_end(metrics())
    assert not (r.any_obstacle or r.any_floor or r.any_monitor_hit)
