"""PickPlace10HzEnv — 10 Hz closed-loop 6-DOF pick-and-place environment.

Every 0.10 s the policy outputs a = (dx, dy, dz, dpitch, dq4, dgrip) in [-1, 1].
Pipeline of one step (docs/pure_rl_10hz_design.md §2, §3.2):

    a -> SafetyShield -> q_cmd
      -> 50 physics substeps: linear interpolation -> latency queue -> velocity limiter
         -> + joint zero bias -> ctrl -> mj_step -> contact accumulation (SuccessJudge)
      -> step-end judgment -> vision latch -> 66D actor obs / 25D critic-only obs -> reward v1.0

Observation: Dict(actor=66D real-sensor features, priv=25D simulator-only features).
The actor features never read privileged simulator state (TCP comes from FK(q_meas)).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import ACTION_DIM, ACTOR_DIM, PRIV_DIM
from .config import load_config, resolve_repo_path
from .judge import StepEndMetrics, SuccessJudge
from .kinematics import (
    CUBE_CENTER_Z,
    JOINT_NAMES,
    SPAWN_X,
    SPAWN_Y,
    SURFACE_Z,
    WS_HI,
    WS_LO,
    SO101Kinematics,
    lin_norm,
    yaw_mod_90,
)
from .observation import ActorObsBuilder, VisionLatch
from .reward import RewardState, StepEvents, compute_reward, potential
from .scene import MonitorClearance, SceneMonitor, bits_to_contacts
from .shield import SafetyShield

START_KINDS = ("ready", "pre_grasp", "grasped", "above_target")
MONITOR_CHECK_SUBSTEPS = (25, 50)


@dataclass
class DRConfig:
    """Domain randomization ranges (episode-level unless noted)."""

    enabled: bool = False
    xy_bias_mm: float = 0.0          # vision xy bias, uniform +-
    xy_jitter_mm: float = 0.0        # vision xy noise per update (Gaussian std)
    yaw_noise_deg: float = 0.0       # vision yaw bias, uniform +-
    friction_scale: tuple[float, float] = (1.0, 1.0)
    mass_scale: tuple[float, float] = (1.0, 1.0)
    latency_ms: tuple[float, float] = (0.0, 0.0)
    joint_zero_deg: float = 0.0      # encoder zero error on arm joints 0..4, uniform +-
    vel_scale: tuple[float, float] = (1.0, 1.0)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DRConfig":
        d = dict(d or {})
        out = cls(enabled=bool(d.get("enabled", False)))
        for key in ("xy_bias_mm", "xy_jitter_mm", "yaw_noise_deg", "joint_zero_deg"):
            if key in d:
                setattr(out, key, float(d[key]))
        for key in ("friction_scale", "mass_scale", "latency_ms", "vel_scale"):
            if key in d:
                lo, hi = d[key]
                setattr(out, key, (float(lo), float(hi)))
        return out


@dataclass
class DRSample:
    friction: float = 1.0
    mass: float = 1.0
    xy_bias: np.ndarray = field(default_factory=lambda: np.zeros(2))
    yaw_bias: float = 0.0
    latency_ms: float = 0.0
    delay_substeps: int = 0
    joint_zero_bias: np.ndarray = field(default_factory=lambda: np.zeros(6))
    vel_scale: float = 1.0


class PickPlace10HzEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        cfg: Optional[dict[str, Any]] = None,
        *,
        dr: str = "clean",
        reset_mix: Optional[dict[str, float]] = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else load_config()
        sim = self.cfg["sim"]

        self.model = mujoco.MjModel.from_xml_path(str(resolve_repo_path(sim["model_xml"])))
        self.data = mujoco.MjData(self.model)
        self.dt_phys = float(self.model.opt.timestep)
        self.frame_skip = int(sim["frame_skip"])
        self.dt = self.dt_phys * self.frame_skip
        self.max_steps = int(sim["max_steps"])
        self.settle_substeps = int(sim["settle_substeps"])
        self.time_limit_s = float(sim["time_limit_s"])

        self.kin = SO101Kinematics.from_model(self.model)
        self.mon = SceneMonitor(self.model)
        self.clearance = MonitorClearance(self.model, self.mon)
        self.shield = SafetyShield(
            self.kin, self.cfg["shield"], self.cfg["action"]["scale"], dt=self.dt, clearance_fn=self.clearance
        )
        self.judge = SuccessJudge(self.cfg["judge"], time_limit_s=self.time_limit_s)
        self.latch = VisionLatch(self.cfg["vision"])
        self.max_vel = np.asarray(self.cfg["shield"]["max_vel"], dtype=np.float64)
        self.obs_builder = ActorObsBuilder(self.kin, self.max_vel, dt=self.dt, time_limit_s=self.time_limit_s)
        self.success_key = str(self.cfg["judge"].get("success_key", "is_success"))

        jids = [int(self.model.joint(n).id) for n in JOINT_NAMES]
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        self.act_ids = np.array([int(self.model.actuator(n).id) for n in JOINT_NAMES], dtype=np.int64)
        self.ctrl_lo = self.model.actuator_ctrlrange[self.act_ids, 0].copy()
        self.ctrl_hi = self.model.actuator_ctrlrange[self.act_ids, 1].copy()

        task = self.cfg["task"]
        self.q_ready = self.kin.ready_pose(
            task["ready_tcp"], task["ready_pitch_deg"], task["ready_q4"], task["ready_grip"]
        )
        self._cube_x_bounds = tuple(task["cube_x_bounds"])
        self._cube_y_bounds = tuple(task["cube_y_bounds"])
        self._cube_z_min = SURFACE_Z - float(task["cube_z_min_below_surface"])

        self._default_friction = self.model.geom_friction[self.mon.cube_gid].copy()
        self._default_mass = float(self.model.body_mass[self.mon.cube_bid])

        self.action_space = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "actor": spaces.Box(-1.0, 1.0, shape=(ACTOR_DIM,), dtype=np.float32),
                "priv": spaces.Box(-1.0, 1.0, shape=(PRIV_DIM,), dtype=np.float32),
            }
        )

        self._dr_presets = {k: DRConfig.from_dict(v) for k, v in self.cfg["dr_presets"].items()}
        self.dr_name = "clean"
        self._dr_cfg = self._dr_presets["clean"]
        self.set_dr(dr)
        self._reset_mix: Optional[tuple[list[str], np.ndarray]] = None
        self.set_reset_mix(reset_mix)

        self._rng = np.random.default_rng(0)
        self._dr_rng = np.random.default_rng([0, 101])
        self._aux_rng = np.random.default_rng([0, 202])
        self._substep_hook: Optional[Callable[["PickPlace10HzEnv"], None]] = None

        # Episode state
        self.spawn = (0.30, 0.0, 0.0)
        self.dr_sample = DRSample()
        self.start_kind = "ready"
        self.q_cmd = self.q_ready.copy()
        self._drv = self.q_ready.copy()
        self._queue = np.zeros((0, ACTION_DIM))
        self.steps = 0
        self._phi_prev = 0.0
        self._prev_action = np.zeros(ACTION_DIM)
        self._last_judge = None
        self._stats: dict[str, Any] = {}

    # ------------------------------------------------------------- settings
    def set_dr(self, name: str) -> None:
        if name not in self._dr_presets:
            raise KeyError(f"unknown DR preset {name!r}; choose from {sorted(self._dr_presets)}")
        self.dr_name = name
        self._dr_cfg = self._dr_presets[name]

    def set_reset_mix(self, probs: Optional[dict[str, float]]) -> None:
        if not probs:
            self._reset_mix = None
            return
        kinds = [k for k in START_KINDS if float(probs.get(k, 0.0)) > 0.0]
        unknown = set(probs) - set(START_KINDS)
        if unknown:
            raise KeyError(f"unknown start kinds {unknown}")
        p = np.array([float(probs[k]) for k in kinds], dtype=np.float64)
        self._reset_mix = (kinds, p / p.sum())

    def set_substep_hook(self, fn: Optional[Callable[["PickPlace10HzEnv"], None]]) -> None:
        self._substep_hook = fn

    # ---------------------------------------------------------- joint frames
    def phys_from_meas(self, q: np.ndarray) -> np.ndarray:
        """Command/measurement frame -> physical joint angles (adds encoder zero error)."""
        return np.clip(q + self.dr_sample.joint_zero_bias, self.kin.ranges[:, 0], self.kin.ranges[:, 1])

    def q_meas(self) -> np.ndarray:
        return self.data.qpos[self.qadr] - self.dr_sample.joint_zero_bias

    def init_command(self, q: np.ndarray) -> None:
        """Reset command integrator, driver state and latency queue to configuration q."""
        self.q_cmd = np.asarray(q, dtype=np.float64).copy()
        self._drv = self.q_cmd.copy()
        self._queue = np.tile(self.q_cmd, (self.dr_sample.delay_substeps, 1))

    def set_robot_config(self, q: np.ndarray) -> None:
        """Teleport the arm to configuration q (measurement frame) and hold it there."""
        q_phys = self.phys_from_meas(np.asarray(q, dtype=np.float64))
        self.data.qpos[self.qadr] = q_phys
        self.data.qvel[self.dadr] = 0.0
        self.data.ctrl[self.act_ids] = np.clip(q_phys, self.ctrl_lo, self.ctrl_hi)
        self.init_command(q)

    def set_cube_pose(self, x: float, y: float, z: float, yaw: float) -> None:
        a = self.mon.cube_qadr
        hy = 0.5 * yaw
        self.data.qpos[a : a + 7] = (x, y, z, np.cos(hy), 0.0, 0.0, np.sin(hy))
        self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0

    def settle(self, n_substeps: int) -> None:
        for _ in range(int(n_substeps)):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._dr_rng = np.random.default_rng([seed, 101])
            self._aux_rng = np.random.default_rng([seed, 202])
        options = options or {}

        sx = float(self._rng.uniform(*SPAWN_X))
        sy = float(self._rng.uniform(*SPAWN_Y))
        syaw = float(self._rng.uniform(-np.pi, np.pi))
        self.spawn = (sx, sy, syaw)
        self.dr_sample = self._sample_dr()
        self._apply_dr_to_model()

        self.place_ready_scene()
        self.latch.reset(*self._vision_measurement())

        kind = options.get("start") or self._sample_start_kind()
        if kind not in START_KINDS:
            raise KeyError(f"unknown start kind {kind!r}")
        if kind != "ready":
            from .start_states import apply_start_state

            if not apply_start_state(self, kind, self._aux_rng):
                kind = "ready"
        self.start_kind = kind
        assert not self.mon.contacts(self.data)["robot_cube"] or kind in ("grasped", "above_target")

        self.judge.reset(has_lifted=kind in ("grasped", "above_target"))
        self.steps = 0
        self._prev_action = np.zeros(ACTION_DIM)
        self._last_judge = None

        q_meas = self.q_meas()
        tcp_meas = self.kin.fk_tcp(q_meas)
        self._update_latch(tcp_meas)
        obs_actor = self.obs_builder.reset(q_meas, self.q_cmd, self.latch)

        c_end = self.mon.contacts(self.data)
        state = self._reward_state(c_end)
        self._phi_prev, stage = potential(state)
        obs = {"actor": obs_actor, "priv": self._priv_obs(c_end, any_obstacle=False)}

        self._stats = {
            "start_kind": kind,
            "max_stage": int(stage),
            "shield_hard_steps": 0,
            "any_collision": False,
            "monitor_hit": False,
            "min_monitor_clear_mm": float("inf"),
            "sum_da2": 0.0,
            "reward_terms_sum": {},
            "return": 0.0,
        }
        info = {
            "spawn": self.spawn,
            "start_kind": kind,
            "dr": self.dr_name,
            "phi": float(self._phi_prev),
            "stage": int(stage),
        }
        return obs, info

    def place_ready_scene(self) -> None:
        """Robot at the ready pose (empty gripper), cube at its spawn pose, settled, clock = 0."""
        sx, sy, syaw = self.spawn
        mujoco.mj_resetData(self.model, self.data)
        self.set_robot_config(self.q_ready)
        self.set_cube_pose(sx, sy, CUBE_CENTER_Z, syaw)
        mujoco.mj_forward(self.model, self.data)
        self.settle(self.settle_substeps)
        self.data.time = 0.0

    def _sample_start_kind(self) -> str:
        if self._reset_mix is None:
            return "ready"
        kinds, p = self._reset_mix
        return str(kinds[int(self._aux_rng.choice(len(kinds), p=p))])

    def _sample_dr(self) -> DRSample:
        dr = self._dr_cfg
        s = DRSample()
        if not dr.enabled:
            return s
        r = self._dr_rng
        s.friction = float(r.uniform(*dr.friction_scale))
        s.mass = float(r.uniform(*dr.mass_scale))
        b = dr.xy_bias_mm * 1e-3
        s.xy_bias = r.uniform(-b, b, size=2) if b > 0 else np.zeros(2)
        s.yaw_bias = float(np.radians(r.uniform(-dr.yaw_noise_deg, dr.yaw_noise_deg))) if dr.yaw_noise_deg > 0 else 0.0
        s.latency_ms = float(r.uniform(*dr.latency_ms))
        s.delay_substeps = int(round(s.latency_ms * 1e-3 / self.dt_phys))
        zb = np.zeros(6)
        if dr.joint_zero_deg > 0:
            zb[:5] = np.radians(r.uniform(-dr.joint_zero_deg, dr.joint_zero_deg, size=5))
        s.joint_zero_bias = zb
        s.vel_scale = float(r.uniform(*dr.vel_scale))
        return s

    def _apply_dr_to_model(self) -> None:
        self.model.geom_friction[self.mon.cube_gid] = self._default_friction
        self.model.geom_friction[self.mon.cube_gid, 0] = self._default_friction[0] * self.dr_sample.friction
        self.model.body_mass[self.mon.cube_bid] = self._default_mass * self.dr_sample.mass

    # ------------------------------------------------------------------ vision
    def _vision_measurement(self) -> tuple[np.ndarray, float]:
        """Simulated top-camera measurement: true pose + episode bias + per-update jitter."""
        gt_xy = self.data.xpos[self.mon.cube_bid][:2].copy()
        jit = self._dr_cfg.xy_jitter_mm * 1e-3 if self._dr_cfg.enabled else 0.0
        noise = self._dr_rng.normal(0.0, jit, size=2) if jit > 0 else np.zeros(2)
        return gt_xy + self.dr_sample.xy_bias + noise, self.mon.cube_yaw(self.data) + self.dr_sample.yaw_bias

    def _update_latch(self, tcp_meas: np.ndarray) -> None:
        gt_xy = self.data.xpos[self.mon.cube_bid][:2].copy()
        meas_xy, meas_yaw = self._vision_measurement()
        self.latch.update(tcp_meas, gt_xy, meas_xy, meas_yaw)

    # ------------------------------------------------------------------- step
    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        res = self.shield.step(a, self.q_cmd, self.q_meas())
        q_prev = self.q_cmd
        q_next = np.asarray(res.q_next, dtype=np.float64).copy()
        self.q_cmd = q_next

        cube_xy_prev = self.data.xpos[self.mon.cube_bid][:2].copy()
        ctrl_seq = self._ctrl_sequence(q_prev, q_next)
        step_min_clr = float("inf")

        self.judge.begin_step()
        for k in range(1, self.frame_skip + 1):
            self.data.ctrl[self.act_ids] = ctrl_seq[k - 1]
            mujoco.mj_step(self.model, self.data)
            self.judge.on_substep(bits_to_contacts(self.mon.contact_bits(self.data)), self._push_check)
            if k in MONITOR_CHECK_SUBSTEPS:
                step_min_clr = min(step_min_clr, self.mon.min_monitor_clearance_mm(self.data))
            if self._substep_hook is not None:
                self._substep_hook(self)

        c_end = self.mon.contacts(self.data)
        tcp_gt = self.mon.tcp_pos(self.data)
        cube_gt = self.mon.cube_pos(self.data)
        metrics = StepEndMetrics(
            both_jaws=bool(c_end["fixed"] and c_end["moving"]),
            h_bottom=self.mon.cube_bottom_above_surface(self.data),
            margin_mm=self.mon.target_margin_mm(self.data),
            resting_on_floor=self.mon.resting_on_floor(self.data, c_end),
            q_grip=float(self.data.qpos[self.qadr[5]]),
            d3_tcp_cube=float(np.linalg.norm(tcp_gt - cube_gt)),
            dxy_tcp_cube=float(np.linalg.norm(tcp_gt[:2] - cube_gt[:2])),
            time_s=float(self.data.time),
        )
        jr = self.judge.on_step_end(metrics)
        self._last_judge = jr
        self.steps += 1

        q_meas = self.q_meas()
        self._update_latch(self.kin.fk_tcp(q_meas))
        obs_actor = self.obs_builder.step(q_meas, self.q_cmd, self.latch, a, float(self.data.time))

        success = bool(getattr(jr, self.success_key))
        oob = (not success) and self._out_of_workspace(cube_gt)
        state = self._reward_state(c_end, metrics=metrics, has_lifted=jr.has_lifted, hold_steps=jr.hold_steps,
                                   resting_inside=jr.resting_inside, fully_released=jr.fully_released)
        events = StepEvents(
            is_success=success,
            out_of_workspace=oob,
            lift_first=bool(jr.lift_first),
            lift_lost=bool(jr.lift_lost),
            any_obstacle=bool(jr.any_obstacle),
            min_monitor_clear_mm=float(step_min_clr),
            cube_xy_prev=cube_xy_prev,
            cube_xy_next=cube_gt[:2].copy(),
            shield_hard=bool(res.shield_hard),
            shield_vel_scale=float(res.vel_scale),
            action=a,
            prev_action=self._prev_action,
        )
        reward, terms, phi_next, stage = compute_reward(self._phi_prev, state, events, self.cfg["reward"])
        self._phi_prev = float(phi_next)

        terminated = success or oob
        truncated = (self.steps >= self.max_steps) and not terminated
        reason = None
        if success:
            reason = "success"
        elif oob:
            reason = "out_of_workspace"
        elif truncated:
            reason = "time_limit"

        st = self._stats
        st["max_stage"] = max(st["max_stage"], int(stage))
        st["shield_hard_steps"] += int(res.shield_hard)
        st["any_collision"] |= bool(jr.any_obstacle)
        st["monitor_hit"] |= bool(jr.any_monitor_hit)
        st["min_monitor_clear_mm"] = min(st["min_monitor_clear_mm"], step_min_clr)
        st["sum_da2"] += float(np.sum((a - self._prev_action) ** 2))
        st["return"] += float(reward)
        for key, val in terms.items():
            st["reward_terms_sum"][key] = st["reward_terms_sum"].get(key, 0.0) + float(val)
        self._prev_action = a

        obs = {"actor": obs_actor, "priv": self._priv_obs(c_end, any_obstacle=bool(jr.any_obstacle))}
        info: dict[str, Any] = {
            "is_success": bool(jr.is_success),
            "is_success_rule": bool(jr.is_success_rule),
            "stage": int(stage),
            "phi": float(phi_next),
            "hold_steps": int(jr.hold_steps),
            "has_lifted": bool(jr.has_lifted),
            "shield_hard": bool(res.shield_hard),
            "shield_vel_scale": float(res.vel_scale),
            "margin_mm": float(metrics.margin_mm),
            "termination_reason": reason,
            "reward_terms": terms,
        }
        if terminated or truncated:
            info["episode_stats"] = self.episode_stats(reason, metrics.margin_mm)
        return obs, float(reward), bool(terminated), bool(truncated), info

    def _ctrl_sequence(self, q_prev: np.ndarray, q_next: np.ndarray) -> np.ndarray:
        """Per-substep actuator targets: linear interpolation -> latency queue -> rate limiter -> + bias.

        Equivalent to processing the substeps one by one; vectorized because the rate
        limiter is inactive in the common case (vel_scale = 1, shield already limited speed).
        """
        fs = self.frame_skip
        w = (np.arange(1, fs + 1, dtype=np.float64) / fs)[:, None]
        seq = q_prev + w * (q_next - q_prev)
        d = self.dr_sample.delay_substeps
        if d > 0:
            buf = np.vstack([self._queue, seq])
            seq, self._queue = buf[:fs], buf[fs:]

        max_step = self.dr_sample.vel_scale * self.max_vel * self.dt_phys
        prev = np.vstack([self._drv, seq[:-1]])
        if np.all(np.abs(seq - prev) <= max_step + 1e-12):
            drv_seq = seq
        else:
            drv_seq = np.empty_like(seq)
            drv = self._drv
            for k in range(fs):
                drv = drv + np.clip(seq[k] - drv, -max_step, max_step)
                drv_seq[k] = drv
        self._drv = drv_seq[-1].copy()
        return np.clip(drv_seq + self.dr_sample.joint_zero_bias, self.ctrl_lo, self.ctrl_hi)

    def _push_check(self) -> tuple[float, bool]:
        return self.mon.cube_bottom_above_surface(self.data), self.mon.bottom_xy_inside(self.data)

    def _out_of_workspace(self, cube: np.ndarray) -> bool:
        x, y, z = float(cube[0]), float(cube[1]), float(cube[2])
        return not (
            self._cube_x_bounds[0] <= x <= self._cube_x_bounds[1]
            and self._cube_y_bounds[0] <= y <= self._cube_y_bounds[1]
            and z >= self._cube_z_min
        )

    # ----------------------------------------------------------- state views
    def _reward_state(
        self,
        c_end: dict[str, bool],
        *,
        metrics: Optional[StepEndMetrics] = None,
        has_lifted: Optional[bool] = None,
        hold_steps: Optional[int] = None,
        resting_inside: Optional[bool] = None,
        fully_released: Optional[bool] = None,
    ) -> RewardState:
        d = self.data
        tcp = self.mon.tcp_pos(d)
        cube = self.mon.cube_pos(d)
        margin = metrics.margin_mm if metrics is not None else self.mon.target_margin_mm(d)
        h = metrics.h_bottom if metrics is not None else self.mon.cube_bottom_above_surface(d)
        q_grip = float(d.qpos[self.qadr[5]])
        if resting_inside is None:
            resting_inside = bool(margin >= 0.0 and self.mon.resting_on_floor(d, c_end))
        if fully_released is None:
            fully_released = bool(
                not c_end["robot_cube"]
                and q_grip >= float(self.cfg["judge"]["release_grip_rad"])
                and float(np.linalg.norm(tcp - cube)) >= float(self.cfg["judge"]["release_sep_m"])
            )
        return RewardState(
            has_lifted=bool(self.judge.has_lifted if has_lifted is None else has_lifted),
            resting_inside=bool(resting_inside),
            fully_released=bool(fully_released),
            bottom_xy_inside=bool(margin >= 0.0),
            both_jaws=bool(c_end["fixed"] and c_end["moving"]),
            q_grip=q_grip,
            tcp=tcp,
            cube=cube,
            h_bottom=float(h),
            margin_mm=float(margin),
            cube_yaw=float(self.mon.cube_yaw(d)),
            ee_yaw=float(self.kin.ee_yaw(d.qpos[self.qadr])),
            hold_steps=int(self.judge.hold_steps if hold_steps is None else hold_steps),
        )

    def _priv_obs(self, c_end: dict[str, bool], *, any_obstacle: bool) -> np.ndarray:
        d = self.data
        cube = self.mon.cube_pos(d)
        vel = d.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 3]
        yaw = self.mon.cube_yaw(d)
        s = self.dr_sample

        def pm(flag: bool) -> float:
            return 1.0 if flag else -1.0

        priv = np.concatenate(
            [
                lin_norm(cube, WS_LO, WS_HI),
                np.clip(vel / 0.50, -1.0, 1.0),
                [float(lin_norm(self.mon.cube_bottom_above_surface(d), 0.0, 0.10))],
                [float(np.clip(self.mon.target_margin_mm(d) / 25.0, -1.0, 1.0))],
                [np.cos(4.0 * yaw), np.sin(4.0 * yaw)],
                [pm(c_end["fixed"]), pm(c_end["moving"]), pm(c_end["cube_floor"]), pm(any_obstacle)],
                [pm(self.judge.has_lifted), float(lin_norm(self.judge.hold_steps, 0.0, 21.0))],
                [
                    float(np.clip((s.friction - 1.0) / 0.40, -1.0, 1.0)),
                    float(np.clip((s.mass - 1.0) / 0.20, -1.0, 1.0)),
                    float(lin_norm(s.latency_ms, 0.0, 100.0)),
                    float(lin_norm(s.vel_scale, 0.70, 1.00)),
                ],
                np.clip(np.degrees(s.joint_zero_bias[:5]) / 1.0, -1.0, 1.0),
            ]
        )
        return np.clip(priv, -1.0, 1.0).astype(np.float32)

    def episode_stats(self, reason: Optional[str], margin_mm: float) -> dict[str, Any]:
        st = self._stats
        jr = self._last_judge
        n = max(1, self.steps)
        return {
            "start_kind": st["start_kind"],
            "spawn": tuple(float(v) for v in self.spawn),
            "dr": self.dr_name,
            "is_success": bool(jr.is_success) if jr is not None else False,
            "is_success_rule": bool(jr.is_success_rule) if jr is not None else False,
            "termination_reason": reason,
            "elapsed_s": float(self.data.time),
            "steps": int(self.steps),
            "max_stage": int(st["max_stage"]),
            "margin_mm": float(margin_mm),
            "final_abs_yaw90_deg": float(abs(np.degrees(yaw_mod_90(self.mon.cube_yaw(self.data))))),
            "any_collision": bool(st["any_collision"]),
            "monitor_hit": bool(st["monitor_hit"]),
            "min_monitor_clear_mm": float(st["min_monitor_clear_mm"]),
            "shield_hard_rate": float(st["shield_hard_steps"]) / n,
            "lift_reset_count": int(jr.lift_reset_count) if jr is not None else 0,
            "rms_da": float(np.sqrt(st["sum_da2"] / (6.0 * n))),
            "return": float(st["return"]),
            "reward_terms_sum": dict(st["reward_terms_sum"]),
        }
