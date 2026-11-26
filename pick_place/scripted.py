"""Scripted (privileged) pick-and-place controller that speaks the env's 4D action interface.

- 판단은 특권 상태(큐브 참값)로 하지만 출력은 정책과 같은 정규화 4D Action 이며 env.step() 으로 실행된다.
  (SIMULATION_PLAN v2.1 Phase 2 데모 정합성 규칙 — 데모 수집·Ref(IK)·파지 격자·판정 테스트에 공용)
- 파지: 수평 닫힘 roll 고정, 큐브 중심을 TCP 에서 접근축 뒤로 a_off, 닫힘축(+c) 방향으로 c_off 에 두고 접근,
  닫으면 움직이는 턱이 큐브를 고정 턱 쪽으로 밀어 정렬하는 순응 파지.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0


@dataclass
class PickPlaceParams:
    place_xy: tuple[float, float] = (0.390, 0.000)
    c_off: float = 0.020             # 큐브 중심의 닫힘축 오프셋 (고정 턱 내측면 = TCP)
    approach_back: float = 0.040     # 사전 파지점: 접근축 뒤로
    min_tcp_above_surface: float = 0.0085  # 턱 최저점(TCP 아래 ~6.1 mm) 보호
    close_wait_steps: int = 10
    lift_dz: float = 0.045
    place_clearance: float = 0.0015  # 내려놓을 때 밑면-바닥 간격
    release: bool = True
    open_wait_steps: int = 6
    retreat_dist: float = 0.060      # 해제 후 접근축 반대 방향 후퇴 거리 (0 = 후퇴 안 함)
    transport_speed: float = 0.5     # 운반 중 Action 크기 상한 (관성 미끄러짐 억제)
    regrasp_theta: Optional[float] = None  # 닫힌 그리퍼 각 > 이 값이면 대각선 파지로 보고 재파지 (Gate 4)
    max_regrasp: int = 2
    segment_timeout: int = 120


@dataclass
class Trace:
    infos: list[dict] = field(default_factory=list)
    phases: list[str] = field(default_factory=list)

    def last(self) -> dict:
        return self.infos[-1]


class WaypointFollower:
    """Drive the env's commanded TCP target toward waypoints using normalized actions."""

    def __init__(self, env) -> None:
        self.env = env
        self.scale = np.asarray(env._action_scale)

    def action_to(self, w: np.ndarray, grip: float, speed: float = 1.0) -> np.ndarray:
        delta = (np.asarray(w) - self.env.tcp_target) / self.scale
        return np.concatenate([np.clip(delta, -speed, speed), [grip]]).astype(np.float32)

    def reached(self, w: np.ndarray, tol_cmd: float = 0.001, tol_meas: float = 0.004) -> bool:
        return (np.linalg.norm(self.env.tcp_target - w) < tol_cmd
                and np.linalg.norm(self.env.eef_position() - w) < tol_meas)


def grasp_frame(env, cube_xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (grasp TCP, approach axis a, closing axis c) for a cube at cube_xyz (FK at the IK solution)."""
    kin = env.kin
    q0 = env.data.qpos[env._joint_qpos_adr[:4]].copy()
    target = np.array(cube_xyz, dtype=np.float64)
    a = c = None
    for _ in range(3):
        ik = kin.solve(target, env._pitch_deg, q0, wrist_roll=env._wrist_roll)
        a, c = kin.approach_axis(), kin.closing_axis()
        sin_p = max(-a[2], 1e-3)
        cube_above = cube_xyz[2] - env._surface_z
        a_off = min(0.006, max(0.0, (cube_above - PickPlaceParams.min_tcp_above_surface) / sin_p))
        target = cube_xyz + a_off * a - PickPlaceParams.c_off * c
        q0 = ik.qpos
    return target, a, c


def run_pick_place(env, params: Optional[PickPlaceParams] = None,
                   hook: Optional[Callable[[Any, dict, str], Optional[str]]] = None,
                   max_steps: Optional[int] = None) -> Trace:
    """Execute the scripted pick-and-place until termination/truncation (or max_steps).

    hook(env, info, phase) may return a new phase name ('stop' ends the run) — used by tests.
    """
    p = params or PickPlaceParams()
    f = WaypointFollower(env)
    tr = Trace()
    cube0 = env.cube_position()
    G, a, c = grasp_frame(env, cube0)
    pre = G - p.approach_back * a
    phase, seg_steps, wait = "to_pre", 0, 0
    grip = GRIP_OPEN
    release_tcp = None
    info_prev: dict = {}
    regrasps = 0
    limit = max_steps or env.max_steps
    for _ in range(limit):
        w = env.tcp_target
        if phase == "to_pre":
            w, grip = pre, GRIP_OPEN
            if f.reached(w):
                phase, seg_steps = "descend", 0
        elif phase == "descend":
            w, grip = G, GRIP_OPEN
            if f.reached(w, tol_meas=0.003):
                phase, wait = "close", 0
        elif phase == "close":
            w, grip = G, GRIP_CLOSE
            wait += 1
            if wait >= p.close_wait_steps:
                theta = float(env.data.qpos[env._grip_qadr])
                if p.regrasp_theta is not None and theta > p.regrasp_theta and regrasps < p.max_regrasp:
                    phase, wait = "reopen", 0      # 엔코더로 대각선 파지 감지 -> 열고 다시 닫기
                    regrasps += 1
                else:
                    phase, seg_steps = "lift", 0
                    lift_w = env.tcp_target + np.array([0, 0, p.lift_dz])
        elif phase == "reopen":
            w, grip = G, GRIP_OPEN
            wait += 1
            if wait >= 4:
                phase, wait = "close", 0
        elif phase == "lift":
            w, grip = lift_w, GRIP_CLOSE
            if f.reached(w, tol_meas=0.006):
                phase, seg_steps = "transport", 0
        elif phase == "transport":
            cube = env.cube_position()
            eef = env.eef_position()
            err = np.asarray(p.place_xy) - cube[:2]
            # 잡힌 큐브-EEF 오프셋을 유지한 채 목표로 이동 (큐브를 쫓지 않음)
            w = np.array([eef[0] + err[0], eef[1] + err[1], lift_w[2]])
            grip = GRIP_CLOSE
            if not info_prev.get("both_jaws_touching", True):
                phase = "dropped"
            elif np.linalg.norm(err) < 0.0015 and np.linalg.norm(eef - env.tcp_target) < 0.006:
                phase, seg_steps = "lower", 0
        elif phase == "lower":
            cube = env.cube_position()
            err = np.asarray(p.place_xy) - cube[:2]
            bottom = env.cube_bottom_above_surface()
            w = env.tcp_target + np.array([err[0], err[1], -(bottom - p.place_clearance)])
            grip = GRIP_CLOSE
            if bottom <= p.place_clearance + 0.0005:
                if p.release:
                    phase, wait = "release", 0
                    release_tcp = env.tcp_target.copy()
                else:
                    phase = "hold_closed"
        elif phase == "hold_closed":
            grip = GRIP_CLOSE
        elif phase == "dropped":
            grip = GRIP_OPEN
        elif phase == "release":
            w, grip = release_tcp, GRIP_OPEN
            wait += 1
            opened = float(env.data.qpos[env._grip_qadr]) >= env._grip_open - 0.05
            if wait >= p.open_wait_steps and opened:
                phase, seg_steps = ("retreat" if p.retreat_dist > 0 else "done"), 0
                # 현재 자세의 접근축으로 후퇴 (파지 위치에서 계산한 축은 pan 이 달라 옆으로 쓸어냄)
                a_now = env.kin.approach_axis(env.data)
                retreat_w = release_tcp - p.retreat_dist * a_now
        elif phase == "retreat":
            w, grip = retreat_w, GRIP_OPEN
            if f.reached(w):
                phase = "done"
        elif phase == "done":
            grip = GRIP_OPEN
        seg_steps += 1
        speed = p.transport_speed if phase in ("transport", "lower") else 1.0
        _, _, term, trunc, info = env.step(f.action_to(w, grip, speed))
        info_prev = info
        tr.infos.append(info)
        tr.phases.append(phase)
        if hook is not None:
            new = hook(env, info, phase)
            if new == "stop":
                break
            if new is not None:
                phase = new
        if term or trunc:
            break
        if seg_steps > p.segment_timeout and phase in ("to_pre", "descend", "lift", "transport", "lower", "retreat"):
            info["scripted_timeout_phase"] = phase
            break
    return tr


def follow_waypoints(env, waypoints: list[np.ndarray], grip: float, tr: Optional[Trace] = None,
                     timeout: int = 120, tol_meas: float = 0.004) -> Trace:
    """Move the TCP through waypoints with a fixed gripper command (used for push/drag scenarios)."""
    f = WaypointFollower(env)
    tr = tr or Trace()
    for w in waypoints:
        w = np.asarray(w, dtype=np.float64)
        for _ in range(timeout):
            _, _, term, trunc, info = env.step(f.action_to(w, grip))
            tr.infos.append(info)
            tr.phases.append("waypoint")
            if term or trunc:
                return tr
            if f.reached(w, tol_meas=tol_meas):
                break
    return tr


def idle(env, steps: int, grip: float = GRIP_OPEN, tr: Optional[Trace] = None) -> Trace:
    f = WaypointFollower(env)
    tr = tr or Trace()
    for _ in range(steps):
        _, _, term, trunc, info = env.step(f.action_to(env.tcp_target, grip))
        tr.infos.append(info)
        tr.phases.append("idle")
        if term or trunc:
            break
    return tr
