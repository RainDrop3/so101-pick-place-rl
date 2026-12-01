"""Strict TERM_PROJECT Advanced success judge, evaluated per 10 Hz step (50 physics substeps).

Pure Python (no mujoco import). The env feeds it:
  * on_substep(c, push_check) after every physics substep   (contact dict from SceneMonitor.contacts)
  * on_step_end(StepEndMetrics) once after the 50th substep
See docs/pure_rl_10hz_design.md section 2, item 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class StepEndMetrics:
    both_jaws: bool          # end-of-step: fixed jaw AND moving jaw touch the cube
    h_bottom: float          # cube lowest corner above surface [m]
    margin_mm: float         # SceneMonitor.target_margin_mm (>= 0: whole bottom inside 50x50 square)
    resting_on_floor: bool   # SceneMonitor.resting_on_floor
    q_grip: float            # physical gripper joint qpos [rad]
    d3_tcp_cube: float       # ||gripperframe - cube center|| [m]
    dxy_tcp_cube: float      # xy distance [m]
    time_s: float            # data.time after the step


@dataclass
class JudgeResult:
    has_lifted: bool = False
    lift_first: bool = False
    lift_lost: bool = False
    resting_inside: bool = False
    fully_released: bool = False
    retreated: bool = False
    hold_steps: int = 0
    hold_steps_rule: int = 0
    is_success: bool = False
    is_success_rule: bool = False
    any_robot_cube: bool = False
    any_obstacle: bool = False
    any_floor: bool = False
    any_monitor_hit: bool = False
    lift_reset_count: int = 0


class SuccessJudge:
    def __init__(self, cfg_judge: dict, time_limit_s: float = 30.0) -> None:
        self.lift_height_m = float(cfg_judge["lift_height_m"])
        self.lift_streak_steps = int(cfg_judge["lift_streak_steps"])
        self.push_reset_height_m = float(cfg_judge["push_reset_height_m"])
        self.hold_steps_cfg = int(cfg_judge["hold_steps"])
        self.release_grip_rad = float(cfg_judge["release_grip_rad"])
        self.release_sep_m = float(cfg_judge["release_sep_m"])
        self.retreat_xy_m = float(cfg_judge["retreat_xy_m"])
        self.time_limit_s = float(time_limit_s)
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self, *, has_lifted: bool = False) -> None:
        self._has_lifted = bool(has_lifted)
        # A start state that already holds the cube in the air never earns the lift milestone.
        self._ever_lifted = bool(has_lifted)
        self._lift_streak = 0
        self._hold_steps = 0
        self._hold_steps_rule = 0
        self._lift_reset_count = 0
        self._lift_first = False
        self.begin_step()

    def begin_step(self) -> None:
        self._any_robot_cube = False
        self._any_obstacle = False
        self._any_floor = False
        self._any_monitor_hit = False
        self._lift_lost = False
        self._lift_first = False

    # ------------------------------------------------------------------ per substep
    def on_substep(
        self,
        c: dict,
        push_check: Optional[Callable[[], tuple[float, bool]]] = None,
    ) -> None:
        self._any_robot_cube |= bool(c["robot_cube"])
        self._any_obstacle |= bool(c["robot_obstacle"])
        self._any_floor |= bool(c["robot_floor"])
        self._any_monitor_hit |= bool(c["monitor_hit"])

        # Anti push/drag: cube on the floor outside the target after having been "lifted".
        if self._has_lifted and c["cube_floor"] and push_check is not None:
            h, inside = push_check()
            if h <= self.push_reset_height_m and not inside:
                self._has_lifted = False
                self._lift_streak = 0
                self._lift_reset_count += 1
                self._lift_lost = True

    # ------------------------------------------------------------------ step end
    def on_step_end(self, m: StepEndMetrics) -> JudgeResult:
        # 1. valid lift (needs consecutive qualifying steps)
        if m.both_jaws and m.h_bottom >= self.lift_height_m:
            self._lift_streak += 1
        else:
            self._lift_streak = 0
        if self._lift_streak >= self.lift_streak_steps and not self._has_lifted:
            self._has_lifted = True
            if not self._ever_lifted:
                self._lift_first = True
            self._ever_lifted = True

        # 2-4. end-of-step conditions
        resting_inside = bool(m.margin_mm >= 0.0 and m.resting_on_floor)
        fully_released = bool(
            (not self._any_robot_cube)
            and m.q_grip >= self.release_grip_rad
            and m.d3_tcp_cube >= self.release_sep_m
        )
        retreated = bool(m.dxy_tcp_cube >= self.retreat_xy_m)

        # 5. consecutive hold counters
        base = self._has_lifted and resting_inside and fully_released
        self._hold_steps = self._hold_steps + 1 if (base and retreated) else 0
        self._hold_steps_rule = self._hold_steps_rule + 1 if base else 0

        # 6. success
        within = m.time_s <= self.time_limit_s + 1e-9
        is_success = self._hold_steps >= self.hold_steps_cfg and within
        is_success_rule = self._hold_steps_rule >= self.hold_steps_cfg and within

        return JudgeResult(
            has_lifted=self._has_lifted,
            lift_first=self._lift_first,
            lift_lost=self._lift_lost,
            resting_inside=resting_inside,
            fully_released=fully_released,
            retreated=retreated,
            hold_steps=self._hold_steps,
            hold_steps_rule=self._hold_steps_rule,
            is_success=bool(is_success),
            is_success_rule=bool(is_success_rule),
            any_robot_cube=self._any_robot_cube,
            any_obstacle=self._any_obstacle,
            any_floor=self._any_floor,
            any_monitor_hit=self._any_monitor_hit,
            lift_reset_count=self._lift_reset_count,
        )

    # ------------------------------------------------------------------ read-only state
    @property
    def has_lifted(self) -> bool:
        return self._has_lifted

    @property
    def hold_steps(self) -> int:
        return self._hold_steps

    @property
    def hold_steps_rule(self) -> int:
        return self._hold_steps_rule

    @property
    def lift_reset_count(self) -> int:
        return self._lift_reset_count
