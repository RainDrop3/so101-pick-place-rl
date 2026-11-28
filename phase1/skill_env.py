"""Candidate C (S08 + S14): Closed-loop 4-Step 6D Skill Parameter RL Environment.

- 100% Sim-to-Real actor observation (6 joint encoders + FK TCP + latched top_view 2D pose
  with Phase 0 Probe 0-C d_xy >= 90 mm latching rule + phase one-hot). No privileged cube_z
  or MuJoCo contact flags are exposed to the actor.
- Lower-level min-jerk trajectory generator + exact analytical 6-DOF IK -> zero servo jitter.
- Supports clean evaluation, training Domain Randomization (DR), and Sim-to-Real stress test
  (+-5 mm XY bias/noise, +-10 deg yaw noise, +-30% friction, 50 ms latency).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from .kinematics_6d import (
    CUBE_CENTER_Z,
    CUBE_HALF,
    JOINT_NAMES,
    SPAWN_X,
    SPAWN_Y,
    SURFACE_Z,
    TARGET_XY,
    SO101AnalyticalIK,
    SceneMonitor,
    min_jerk,
    yaw_mod_90,
)
from .reward import compute_skill_step_reward

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "pick_place_scene.xml"


@dataclass
class DRConfig:
    enabled: bool = False
    xy_bias_mm: float = 0.0          # Episode-level uniform [-xy_bias_mm, +xy_bias_mm]
    xy_jitter_mm: float = 0.0        # Step-level Gaussian std (mm)
    yaw_noise_deg: float = 0.0       # Uniform [-yaw_noise_deg, +yaw_noise_deg]
    friction_scale_range: tuple[float, float] = (1.0, 1.0)
    mass_scale_range: tuple[float, float] = (1.0, 1.0)
    latency_ms_range: tuple[float, float] = (0.0, 0.0)
    joint_zero_error_deg: float = 0.0  # Episode-level uniform [-deg, +deg] bias on arm joints 0..4

    @staticmethod
    def clean() -> "DRConfig":
        return DRConfig(enabled=False)

    @staticmethod
    def half_train_dr() -> "DRConfig":
        """50% strength DR for 3-stage gradual curriculum."""
        return DRConfig(
            enabled=True,
            xy_bias_mm=2.5,
            xy_jitter_mm=0.5,
            yaw_noise_deg=5.0,
            friction_scale_range=(0.85, 1.15),
            mass_scale_range=(0.90, 1.10),
            latency_ms_range=(0.0, 25.0),
            joint_zero_error_deg=0.0,
        )

    @staticmethod
    def train_dr() -> "DRConfig":
        return DRConfig(
            enabled=True,
            xy_bias_mm=5.0,
            xy_jitter_mm=1.0,
            yaw_noise_deg=10.0,
            friction_scale_range=(0.70, 1.30),
            mass_scale_range=(0.80, 1.20),
            latency_ms_range=(0.0, 50.0),
            joint_zero_error_deg=0.0,
        )

    @staticmethod
    def stress_eval() -> "DRConfig":
        """Standard-Stress benchmark (+-5 mm XY, 1 mm jitter, +-10 deg yaw, +-30% fric, +-10% mass, 50 ms)."""
        return DRConfig(
            enabled=True,
            xy_bias_mm=5.0,
            xy_jitter_mm=1.0,
            yaw_noise_deg=10.0,
            friction_scale_range=(0.70, 1.30),
            mass_scale_range=(0.90, 1.10),
            latency_ms_range=(50.0, 50.0),
            joint_zero_error_deg=0.0,
        )

    @staticmethod
    def hard_stress_eval() -> "DRConfig":
        """Hard-Stress benchmark (+-7 mm XY, 1.5 mm jitter, +-15 deg yaw, +-40% fric, +-15% mass, 80 ms, +-1.0 deg joint zero error)."""
        return DRConfig(
            enabled=True,
            xy_bias_mm=7.0,
            xy_jitter_mm=1.5,
            yaw_noise_deg=15.0,
            friction_scale_range=(0.60, 1.40),
            mass_scale_range=(0.85, 1.15),
            latency_ms_range=(80.0, 80.0),
            joint_zero_error_deg=1.0,
        )


class PickPlaceSkill6DEnv(gym.Env):
    """4-step closed-loop 6D skill parameter MDP for Advanced single-cube Pick-and-Place."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        model_path: Optional[str | Path] = None,
        dr_config: Optional[DRConfig] = None,
        train_seed_offset: int = 1000,
        asymmetric: bool = False,
    ) -> None:
        super().__init__()
        self.model_path = Path(model_path or DEFAULT_MODEL_PATH).resolve()
        self.dr = dr_config or DRConfig.clean()
        self.train_seed_offset = int(train_seed_offset)
        self.asymmetric = bool(asymmetric)

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.ik = SO101AnalyticalIK(self.model)
        self.mon = SceneMonitor(self.model)

        self._default_cube_friction = self.model.geom_friction[self.mon.cube_gid].copy()
        self._default_cube_mass = float(self.model.body_mass[self.mon.cube_bid])

        # Ready pose: (0.23, 0.0, 0.14), pitch=55 deg, open gripper (unoccluded d_xy >= 90 mm)
        q_r5, _ = self.ik.solve_with_pitch_clamp(np.array([0.23, 0.0, 0.14]), 55.0, 0.0)
        assert q_r5 is not None
        self._q_ready = np.concatenate([q_r5, [0.50]])

        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        if self.asymmetric:
            self.observation_space = spaces.Dict({
                "actor": spaces.Box(-1.0, 1.0, shape=(24,), dtype=np.float32),
                "critic": spaces.Box(-1.0, 1.0, shape=(33,), dtype=np.float32),
            })
        else:
            self.observation_space = spaces.Box(-1.0, 1.0, shape=(24,), dtype=np.float32)

        self._rng = np.random.default_rng(self.train_seed_offset)
        self._dr_rng = np.random.default_rng(self.train_seed_offset + 7)
        self._episode_counter = 0

        # Episode state
        self._phase = 0
        self._hold_steps = 0
        self._sim_step_hook: Any = None
        self._q_cmd = self._q_ready.copy()
        self._cmd_queue: deque[np.ndarray] = deque()
        self._delay_steps = 0
        self._xy_bias = np.zeros(2, dtype=np.float64)
        self._yaw_bias = 0.0
        self._joint_zero_bias = np.zeros(6, dtype=np.float64)
        self._friction_scale = 1.0
        self._mass_scale = 1.0
        self._latency_ms = 0.0
        self._latched_xy = np.array([0.30, 0.0], dtype=np.float64)
        self._latched_yaw = 0.0
        self._is_latched = False
        self._pick_pitch_deg = 75.0
        self._pick_q4 = 0.0
        self._grasp_tcp = np.array([0.30, 0.0, 0.01], dtype=np.float64)
        self._place_tcp = np.array([0.39, 0.0, 0.02], dtype=np.float64)
        self._place_pitch_deg = 50.0
        self._place_q4 = 0.0
        self._g_close_cmd = 0.05
        self._has_lifted = False
        self._any_abnormal_col = False
        self._min_mon_clear_mm = 999.0
        self._monitor_hit = False
        self._pre_grasp_push_mm = 0.0
        self._spawn = (0.30, 0.0, 0.0)
        self._funnel = {
            "reach": False,
            "grasp": False,
            "lift": False,
            "transport": False,
            "release": False,
            "hold2s": False,
        }

    # --------------------------------------------------------- sensor/latching
    def _update_vision_observation(self, *, force: bool = False) -> None:
        """Update observed 2D cube pose using Phase 0 Probe 0-C latching rule.

        Probe 0-C verified: ready pose (0.23, 0.0, 0.14) has 99.4% visibility (0% occlusion,
        1.13 mm XY error, 0.84 deg yaw std), and during approach d_xy >= 90 mm is unoccluded.
        """
        tcp_xy = self.data.site_xpos[self.mon.sid_tcp][:2]
        gt_xy = self.data.xpos[self.mon.cube_bid][:2]
        d_xy = float(np.linalg.norm(tcp_xy - gt_xy))
        if force or d_xy >= 0.090:
            jitter = (
                self._dr_rng.normal(0.0, self.dr.xy_jitter_mm * 1e-3, size=2)
                if self.dr.enabled and self.dr.xy_jitter_mm > 0.0
                else np.zeros(2)
            )
            self._latched_xy = gt_xy + self._xy_bias + jitter
            self._latched_yaw = self.mon.cube_yaw(self.data) + self._yaw_bias
            self._is_latched = False
        else:
            self._is_latched = True

    def _build_actor_obs(self) -> np.ndarray:
        q = self.data.qpos[self.ik.qadrs] - self._joint_zero_bias
        lo, hi = self.ik.ranges[:, 0], self.ik.ranges[:, 1]
        q_norm = 2.0 * (q - lo) / np.maximum(hi - lo, 1e-9) - 1.0

        tcp = self.data.site_xpos[self.mon.sid_tcp]
        ws_lo = np.array([0.15, -0.15, SURFACE_Z])
        ws_hi = np.array([0.45, 0.15, SURFACE_Z + 0.22])
        tcp_norm = 2.0 * (tcp - ws_lo) / (ws_hi - ws_lo) - 1.0

        cube_xy_norm = 2.0 * (self._latched_xy - ws_lo[:2]) / (ws_hi[:2] - ws_lo[:2]) - 1.0
        yaw4 = np.array([np.cos(4.0 * self._latched_yaw), np.sin(4.0 * self._latched_yaw)])
        rel_cube_tcp = np.clip((self._latched_xy - tcp[:2]) / 0.20, -1.0, 1.0)
        rel_tgt_cube = np.clip((TARGET_XY - self._latched_xy) / 0.20, -1.0, 1.0)

        grip_err = float(np.clip((q[5] - self._q_cmd[5]) / 0.05, -1.0, 1.0))
        latch_flag = 1.0 if self._is_latched else -1.0
        phase_oh = np.zeros(4, dtype=np.float64)
        if 0 <= self._phase < 4:
            phase_oh[self._phase] = 1.0
        t_norm = float(np.clip(self.data.time / 30.0, 0.0, 1.0)) * 2.0 - 1.0

        obs = np.concatenate([
            q_norm,
            tcp_norm,
            cube_xy_norm,
            yaw4,
            rel_cube_tcp,
            rel_tgt_cube,
            [grip_err, latch_flag],
            phase_oh,
            [t_norm],
        ])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def _build_privileged_obs(self) -> np.ndarray:
        """9D simulator privileged state (strictly Critic-only in Asymmetric AC):
        [gt_cube_xy_err(2), gt_cube_z(1), xy_bias(2), yaw_bias(1), friction_scale(1), mass_scale(1), delay_norm(1)]
        """
        gt_xy = self.data.xpos[self.mon.cube_bid][:2]
        gt_z = float(self.data.xpos[self.mon.cube_bid][2])
        gt_cube_xy_err = np.clip((gt_xy - TARGET_XY) / 0.20, -1.0, 1.0)
        gt_cube_z = float(np.clip((gt_z - SURFACE_Z) / 0.15 * 2.0 - 1.0, -1.0, 1.0))
        xy_bias_norm = np.clip(self._xy_bias / 0.008, -1.0, 1.0)
        yaw_bias_norm = float(np.clip(self._yaw_bias / np.radians(15.0), -1.0, 1.0))
        fric_norm = float(np.clip((self._friction_scale - 1.0) / 0.40, -1.0, 1.0))
        mass_norm = float(np.clip((self._mass_scale - 1.0) / 0.20, -1.0, 1.0))
        delay_norm = float(np.clip(self._latency_ms / 80.0 * 2.0 - 1.0, -1.0, 1.0))
        priv = np.concatenate([
            gt_cube_xy_err,
            [gt_cube_z],
            xy_bias_norm,
            [yaw_bias_norm, fric_norm, mass_norm, delay_norm],
        ])
        return np.clip(priv, -1.0, 1.0).astype(np.float32)

    def _build_obs(self) -> np.ndarray | dict[str, np.ndarray]:
        actor_obs = self._build_actor_obs()
        if not self.asymmetric:
            return actor_obs
        critic_obs = np.concatenate([actor_obs, self._build_privileged_obs()]).astype(np.float32)
        return {"actor": actor_obs, "critic": critic_obs}

    # ------------------------------------------------------- low-level control
    def _apply_ctrl_with_latency(self, q_target: np.ndarray) -> None:
        self._q_cmd = q_target.copy()
        q_phys = np.clip(
            q_target + self._joint_zero_bias, self.ik.ranges[:, 0], self.ik.ranges[:, 1]
        )
        if self._delay_steps <= 0:
            self.data.ctrl[self.ik.act_ids] = q_phys
        else:
            self._cmd_queue.append(q_phys.copy())
            if len(self._cmd_queue) > self._delay_steps:
                delayed = self._cmd_queue.popleft()
                self.data.ctrl[self.ik.act_ids] = delayed
            else:
                self.data.ctrl[self.ik.act_ids] = self._cmd_queue[0]

    def _step_min_jerk(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        duration_s: float,
        *,
        linear_grip: bool = False,
        check_monitor: bool = False,
        check_collision: bool = True,
        track_cube_speed: bool = False,
    ) -> float:
        n_steps = max(1, int(round(duration_s / self.model.opt.timestep)))
        peak_speed = 0.0
        for k in range(1, n_steps + 1):
            u = k / n_steps
            s_arm = min_jerk(u)
            s_grip = u if linear_grip else s_arm
            q_t = q_start.copy()
            q_t[:5] = (1.0 - s_arm) * q_start[:5] + s_arm * q_end[:5]
            q_t[5] = (1.0 - s_grip) * q_start[5] + s_grip * q_end[5]
            self._apply_ctrl_with_latency(q_t)
            mujoco.mj_step(self.model, self.data)
            if self._sim_step_hook is not None:
                self._sim_step_hook(self)

            if track_cube_speed and (k % 5 == 0 or k == n_steps):
                spd = self.mon.cube_speed(self.data)
                if spd > peak_speed:
                    peak_speed = spd
            if check_collision and (k % 10 == 0 or k == n_steps):
                c = self.mon.contacts(self.data)
                if c["robot_obstacle"]:
                    self._any_abnormal_col = True
                if c["monitor_hit"]:
                    self._monitor_hit = True
            if check_monitor and (k % 15 == 0 or k == n_steps):
                mc = self.mon.min_monitor_clearance_mm(self.data)
                if mc < self._min_mon_clear_mm:
                    self._min_mon_clear_mm = mc
        return peak_speed

    # ------------------------------------------------------------------- reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        if seed is not None:
            # Exact same spawn RNG as PickPlaceEnv / Phase 0 probes
            self._rng = np.random.default_rng(seed)
            self._dr_rng = np.random.default_rng([seed, 101])
        else:
            self._episode_counter += 1

        sx = float(self._rng.uniform(*SPAWN_X))
        sy = float(self._rng.uniform(*SPAWN_Y))
        syaw = float(self._rng.uniform(-np.pi, np.pi))
        self._spawn = (sx, sy, syaw)

        # Apply Domain Randomization (runtime only; models/ untouched)
        self.model.geom_friction[self.mon.cube_gid] = self._default_cube_friction
        self.model.body_mass[self.mon.cube_bid] = self._default_cube_mass
        self._xy_bias = np.zeros(2, dtype=np.float64)
        self._yaw_bias = 0.0
        self._delay_steps = 0
        self._joint_zero_bias = np.zeros(6, dtype=np.float64)
        self._friction_scale = 1.0
        self._mass_scale = 1.0
        self._latency_ms = 0.0

        if self.dr.enabled:
            f_scale = float(self._dr_rng.uniform(*self.dr.friction_scale_range))
            m_scale = float(self._dr_rng.uniform(*self.dr.mass_scale_range))
            self._friction_scale = f_scale
            self._mass_scale = m_scale
            self.model.geom_friction[self.mon.cube_gid, 0] = self._default_cube_friction[0] * f_scale
            self.model.body_mass[self.mon.cube_bid] = self._default_cube_mass * m_scale
            if self.dr.xy_bias_mm > 0.0:
                self._xy_bias = self._dr_rng.uniform(
                    -self.dr.xy_bias_mm * 1e-3, self.dr.xy_bias_mm * 1e-3, size=2
                )
            if self.dr.yaw_noise_deg > 0.0:
                self._yaw_bias = float(
                    np.radians(self._dr_rng.uniform(-self.dr.yaw_noise_deg, self.dr.yaw_noise_deg))
                )
            lat_ms = float(self._dr_rng.uniform(*self.dr.latency_ms_range))
            self._latency_ms = lat_ms
            self._delay_steps = int(round((lat_ms * 1e-3) / self.model.opt.timestep))
            if self.dr.joint_zero_error_deg > 0.0:
                self._joint_zero_bias[:5] = np.radians(
                    self._dr_rng.uniform(
                        -self.dr.joint_zero_error_deg, self.dr.joint_zero_error_deg, size=5
                    )
                )

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.ik.qadrs] = self._q_ready
        self.data.ctrl[self.ik.act_ids] = self._q_ready
        hy = 0.5 * syaw
        self.data.qpos[self.mon.cube_qadr : self.mon.cube_qadr + 7] = (
            sx, sy, CUBE_CENTER_Z, np.cos(hy), 0.0, 0.0, np.sin(hy)
        )
        self.data.qvel[self.mon.cube_dadr : self.mon.cube_dadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

        # Settle cube (0.1 s) then reset sim clock to 0.0
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.data.time = 0.0

        self._phase = 0
        self._hold_steps = 0
        self._q_cmd = self._q_ready.copy()
        self._cmd_queue = deque([self._q_ready.copy()] * max(1, self._delay_steps))
        self._has_lifted = False
        self._any_abnormal_col = False
        self._min_mon_clear_mm = 999.0
        self._monitor_hit = False
        self._pre_grasp_push_mm = 0.0
        self._funnel = {k: False for k in self._funnel}
        self._cube_init_xy = self.data.xpos[self.mon.cube_bid][:2].copy()

        self._update_vision_observation(force=True)
        return self._build_obs(), {"spawn": self._spawn}

    # -------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(6), -1.0, 1.0)
        reward = 0.0
        reward_terms: dict[str, float] = {}
        terminated = False
        truncated = False
        info: dict[str, Any] = {}

        if self._phase == 0:
            # --- STEP 0: 6D Pick Pose & Open Width ---
            dx_pick = float(a[0] * 0.008)               # [-8, +8] mm
            dy_pick = float(a[1] * 0.008)               # [-8, +8] mm
            dz_pick = float(a[2] * 0.003)               # [-3, +3] mm
            pitch_tgt = float(np.clip(75.0 + a[3] * 6.0, 68.0, 81.0))
            droll_pick = float(np.radians(a[4] * 10.0))
            g_open = float(0.51 + a[5] * 0.07)          # [0.44, 0.58] rad

            obs_xyz = np.array([
                self._latched_xy[0] + dx_pick,
                self._latched_xy[1] + dy_pick,
                SURFACE_Z + CUBE_HALF + dz_pick,
            ], dtype=np.float64)
            ym90 = yaw_mod_90(self._latched_yaw) + droll_pick

            q0_est = float(-np.arctan2(obs_xyz[1] - self.ik.p_pan[1], obs_xyz[0] - self.ik.p_pan[0]))
            p_cur = pitch_tgt
            q_grasp5 = None
            grasp_tcp = obs_xyz.copy()
            for _ in range(4):
                pr = np.radians(p_cur)
                q4 = self.ik.roll_for_closing_yaw(q0_est, pr, ym90)
                c_axis = self.ik.closing_axis_world(q0_est, pr, q4)
                tcp_t = obs_xyz - 0.020 * c_axis
                tcp_t[2] = max(tcp_t[2], SURFACE_Z + 0.0085)
                q_sol, p_used = self.ik.solve_with_pitch_clamp(tcp_t, pitch_tgt, q4)
                if q_sol is None:
                    break
                q_grasp5 = q_sol
                p_cur = p_used
                q0_est = float(q_sol[0])
                grasp_tcp = tcp_t

            if q_grasp5 is None:
                reward, reward_terms = compute_skill_step_reward(
                    phase=0, action=a, metrics={"ik_ok": False}
                )
                terminated = True
                info = self._final_info(success=False, margin_mm=-99.0, final_ym90=45.0)
                info["reward_terms"] = reward_terms
                return self._build_obs(), float(reward), terminated, truncated, info

            self._pick_pitch_deg = p_cur
            self._pick_q4 = float(q_grasp5[4])
            self._grasp_tcp = grasp_tcp.copy()

            a_pick = self.ik.approach_axis_world(float(q_grasp5[0]), np.radians(p_cur))
            pre_tcp = grasp_tcp - 0.055 * a_pick
            pre_tcp[2] = max(pre_tcp[2], SURFACE_Z + 0.065)
            q_pre5, _ = self.ik.solve_with_pitch_clamp(pre_tcp, p_cur, self._pick_q4)
            if q_pre5 is None:
                q_pre5 = self._q_ready[:5].copy()

            q_pre = np.concatenate([q_pre5, [g_open]])
            q_desc = np.concatenate([q_grasp5, [g_open]])

            self._step_min_jerk(self._q_cmd, q_pre, 0.40)
            self._step_min_jerk(q_pre, q_desc, 0.45)
            self._step_min_jerk(q_desc, q_desc, 0.05)

            self._pre_grasp_push_mm = float(
                np.linalg.norm(self.data.xpos[self.mon.cube_bid][:2] - self._cube_init_xy) * 1000.0
            )
            dist_eef_cube = float(
                np.linalg.norm(self.data.site_xpos[self.mon.sid_tcp] - self.data.xpos[self.mon.cube_bid])
            )
            if dist_eef_cube <= 0.035:
                self._funnel["reach"] = True

            reward, reward_terms = compute_skill_step_reward(
                phase=0,
                action=a,
                metrics={
                    "ik_ok": True,
                    "dist_eef_cube_m": dist_eef_cube,
                    "pre_grasp_push_mm": self._pre_grasp_push_mm,
                    "abnormal_collision": self._any_abnormal_col,
                },
            )
            self._phase = 1
            self._update_vision_observation()

        elif self._phase == 1:
            # --- STEP 1: Continuous Gripper Close & Vertical Lift ---
            g_close = float(0.05 + a[0] * 0.05)         # [0.00, 0.10] rad
            close_dur = float(0.35 + a[1] * 0.15)       # [0.20, 0.50] s
            lift_dz = float(0.062 + a[2] * 0.012)       # [50, 74] mm
            lift_dx = float(a[3] * 0.004)
            lift_dy = float(a[4] * 0.004)
            lift_dur = float(0.50 + a[5] * 0.10)        # [0.40, 0.60] s
            self._g_close_cmd = g_close

            q_start = self._q_cmd.copy()
            q_closed = q_start.copy()
            q_closed[5] = g_close
            peak_spd = self._step_min_jerk(
                q_start, q_closed, close_dur, linear_grip=True, track_cube_speed=True
            )
            self._step_min_jerk(q_closed, q_closed, 0.15, linear_grip=True)

            c_close = self.mon.contacts(self.data)
            both_close = bool(c_close["fixed"] and c_close["moving"])
            if both_close:
                self._funnel["grasp"] = True

            lift_tcp = self._grasp_tcp + np.array([lift_dx, lift_dy, lift_dz])
            q_lift5, _ = self.ik.solve_with_pitch_clamp(lift_tcp, self._pick_pitch_deg, self._pick_q4)
            if q_lift5 is None:
                q_lift5 = q_closed[:5].copy()
            q_lift = np.concatenate([q_lift5, [g_close]])
            self._step_min_jerk(q_closed, q_lift, lift_dur)
            self._step_min_jerk(q_lift, q_lift, 0.10)

            c_lift = self.mon.contacts(self.data)
            lift_h = self.mon.cube_bottom_above_surface(self.data)
            lifted_ok = bool(c_lift["fixed"] and c_lift["moving"] and lift_h >= 0.025)

            reward, reward_terms = compute_skill_step_reward(
                phase=1,
                action=a,
                metrics={
                    "both_jaws_after_close": both_close,
                    "lifted_25mm": lifted_ok,
                    "peak_close_speed_mps": peak_spd,
                    "abnormal_collision": self._any_abnormal_col,
                },
            )
            if lifted_ok:
                self._has_lifted = True
                self._funnel["lift"] = True
            else:
                terminated = True
                info = self._final_info(success=False, margin_mm=-99.0, final_ym90=45.0)
                info["reward_terms"] = reward_terms
                return self._build_obs(), float(reward), terminated, truncated, info

            self._phase = 2
            self._update_vision_observation()

        elif self._phase == 2:
            # --- STEP 2: 6D Transport (pitch 75->50, roll derot) & Lower to Soft-Drop Height ---
            # 100% Sim-to-Real: pure FK held-cube nominal geometry (zero privileged cube_pos)
            dx_place = float(-0.006 + a[0] * 0.008)     # [-14, +2] mm around X=0.390
            dy_place = float(a[1] * 0.008)              # [-8, +8] mm around Y=0.000
            z_clear = float(0.009 + a[2] * 0.005)       # [4, 14] mm above floor
            pitch_place_tgt = float(50.5 + a[3] * 4.5)  # [46, 55] deg
            droll_place = float(np.radians(a[4] * 10.0))
            trans_dur = float(0.85 + a[5] * 0.20)       # [0.65, 1.05] s

            q0_p_est = float(-np.arctan2(TARGET_XY[1] - self.ik.p_pan[1], TARGET_XY[0] - self.ik.p_pan[0]))
            q4_place = self.ik.roll_for_closing_yaw(q0_p_est, np.radians(pitch_place_tgt), droll_place)
            c_place = self.ik.closing_axis_world(q0_p_est, np.radians(pitch_place_tgt), q4_place)

            high_cube = np.array([TARGET_XY[0] + dx_place, TARGET_XY[1] + dy_place, SURFACE_Z + CUBE_HALF + 0.055])
            high_tcp = high_cube - 0.0130 * c_place
            q_high5, pitch_high = self.ik.solve_with_pitch_clamp(high_tcp, pitch_place_tgt, q4_place)
            if q_high5 is None:
                q_high5 = self._q_cmd[:5].copy()
                pitch_high = pitch_place_tgt
            q_high = np.concatenate([q_high5, [self._g_close_cmd]])

            q_mid = 0.5 * (self._q_cmd + q_high)
            self._step_min_jerk(self._q_cmd, q_mid, 0.5 * trans_dur, check_monitor=True)
            self._step_min_jerk(q_mid, q_high, 0.5 * trans_dur, check_monitor=True)

            tilt_rad = abs(np.radians(self._pick_pitch_deg - pitch_high))
            half_vert = CUBE_HALF * (np.cos(tilt_rad) + np.sin(tilt_rad))
            place_cube = np.array([
                TARGET_XY[0] + dx_place,
                TARGET_XY[1] + dy_place,
                SURFACE_Z + half_vert + z_clear,
            ])
            c_place_exact = self.ik.closing_axis_world(float(q_high5[0]), np.radians(pitch_high), q4_place)
            place_tcp = place_cube - 0.0130 * c_place_exact
            place_tcp[2] = max(place_tcp[2], SURFACE_Z + 0.0080)

            q_place5, pitch_place = self.ik.solve_with_pitch_clamp(place_tcp, pitch_high, q4_place)
            if q_place5 is None:
                q_place5 = q_high5.copy()
                pitch_place = pitch_high
            q_place = np.concatenate([q_place5, [self._g_close_cmd]])

            self._step_min_jerk(q_high, q_place, 0.45, check_monitor=True)
            self._step_min_jerk(q_place, q_place, 0.10, check_monitor=True)

            self._place_tcp = place_tcp.copy()
            self._place_pitch_deg = pitch_place
            self._place_q4 = q4_place

            c_tr = self.mon.contacts(self.data)
            cube_xy = self.data.xpos[self.mon.cube_bid][:2]
            dist_tgt = float(np.linalg.norm(cube_xy - TARGET_XY))
            both_tr = bool(c_tr["fixed"] and c_tr["moving"])
            if both_tr and dist_tgt <= 0.030:
                self._funnel["transport"] = True

            reward, reward_terms = compute_skill_step_reward(
                phase=2,
                action=a,
                metrics={
                    "both_jaws_after_transport": both_tr,
                    "dist_cube_target_xy_m": dist_tgt,
                    "min_monitor_clear_mm": self._min_mon_clear_mm,
                    "abnormal_collision": self._any_abnormal_col,
                },
            )
            self._phase = 3
            self._update_vision_observation()

        elif self._phase == 3:
            # --- STEP 3: Soft-Drop Micro-Open, Retreat & Strict 2.0s Hold Evaluation ---
            g_rel = float(0.30 + a[0] * 0.08)            # [0.22, 0.38] rad
            open_dur = float(0.10 + a[1] * 0.05)         # [0.05, 0.15] s
            ret_neg_a = float(0.060 + a[2] * 0.020)      # [40, 80] mm along -a
            ret_up_z = float(0.028 + a[3] * 0.017)       # [11, 45] mm along +Z
            ret_dur = float(0.35 + a[4] * 0.10)          # [0.25, 0.45] s
            wait_s = float((a[5] + 1.0) * 0.03)          # [0.00, 0.06] s

            q_start = self._q_cmd.copy()
            q_open = q_start.copy()
            q_open[5] = g_rel

            a_place = self.ik.approach_axis_world(float(q_start[0]), np.radians(self._place_pitch_deg))
            ret_tcp = self._place_tcp - ret_neg_a * a_place + np.array([0.0, 0.0, ret_up_z])
            q_ret5, _ = self.ik.solve_with_pitch_clamp(ret_tcp, self._place_pitch_deg, self._place_q4)
            if q_ret5 is None:
                q_ret5 = self._q_ready[:5].copy()
            q_ret = np.concatenate([q_ret5, [g_rel]])

            self._step_min_jerk(q_start, q_open, open_dur, linear_grip=True, check_monitor=True)
            if wait_s > 0.004:
                self._step_min_jerk(q_open, q_open, wait_s, check_monitor=True)
            self._step_min_jerk(q_open, q_ret, ret_dur, check_monitor=True)

            # Strict 2.0s consecutive hold check (20 Hz -> 41 consecutive steps = 2.00 s)
            frame_skip = 25  # 0.05 s per step
            hold_steps = 0
            max_hold_steps = 0
            for _ in range(56):
                robot_any = False
                for _ in range(frame_skip):
                    self._apply_ctrl_with_latency(q_ret)
                    mujoco.mj_step(self.model, self.data)
                    if self._sim_step_hook is not None:
                        self._sim_step_hook(self)
                    c = self.mon.contacts(self.data)
                    if c["robot_cube"]:
                        robot_any = True
                    if c["monitor_hit"]:
                        self._monitor_hit = True
                        self._any_abnormal_col = True
                margin_now = self.mon.target_margin_mm(self.data)
                resting_now = self.mon.resting_on_floor(self.data)
                sep_now = float(
                    np.linalg.norm(
                        self.data.site_xpos[self.mon.sid_tcp] - self.data.xpos[self.mon.cube_bid]
                    )
                ) >= 0.035
                released_now = (not robot_any) and sep_now
                if self._has_lifted and margin_now >= 0.0 and resting_now and released_now:
                    self._funnel["release"] = True
                    hold_steps += 1
                    self._hold_steps = hold_steps
                    if hold_steps > max_hold_steps:
                        max_hold_steps = hold_steps
                    if hold_steps >= 41:
                        break
                else:
                    hold_steps = 0
                    self._hold_steps = 0

            final_margin_mm = self.mon.target_margin_mm(self.data)
            final_yaw_rad = self.mon.cube_yaw(self.data)
            final_abs_ym90 = abs(float(np.degrees(yaw_mod_90(final_yaw_rad))))
            within_time = float(self.data.time) <= 30.0
            success = bool(max_hold_steps >= 41 and within_time)
            if success:
                self._funnel["hold2s"] = True

            reward, reward_terms = compute_skill_step_reward(
                phase=3,
                action=a,
                metrics={
                    "is_success": success,
                    "margin_mm": final_margin_mm,
                    "final_yaw_rad": final_yaw_rad,
                    "elapsed_time_s": float(self.data.time),
                    "min_monitor_clear_mm": self._min_mon_clear_mm,
                    "abnormal_collision": self._any_abnormal_col,
                    "monitor_hit": self._monitor_hit,
                },
            )
            terminated = True
            self._phase = 4
            info = self._final_info(success=success, margin_mm=final_margin_mm, final_ym90=final_abs_ym90)
            info["reward_terms"] = reward_terms

        return self._build_obs(), float(reward), terminated, truncated, info

    def _final_info(self, *, success: bool, margin_mm: float, final_ym90: float) -> dict[str, Any]:
        if success:
            reason = "success_2s_hold"
        elif self._phase == 0:
            reason = "ik_unreachable"
        elif self._phase == 1:
            reason = "lift_failed"
        elif float(self.data.time) > 30.0:
            reason = "timeout_30s"
        elif margin_mm < 0.0:
            reason = "outside_target_square"
        else:
            reason = "hold_incomplete"
        return {
            "is_success": bool(success),
            "termination_reason": reason,
            "margin_mm": float(margin_mm),
            "final_abs_ym90_deg": float(final_ym90),
            "elapsed_time_s": float(self.data.time),
            "abnormal_collision": bool(self._any_abnormal_col),
            "monitor_hit": bool(self._monitor_hit),
            "min_monitor_clear_mm": float(self._min_mon_clear_mm),
            "pre_grasp_push_mm": float(self._pre_grasp_push_mm),
            "funnel": dict(self._funnel),
            "spawn": self._spawn,
        }
