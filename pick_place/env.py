"""MuJoCo environment for the Advanced Pick-and-Place task (TERM_PROJECT.pdf).

성공 판정은 SIMULATION_PLAN.md v2.1 §2-2 (착수 전 필수 수정 M1·M2 반영)를 따른다.

1) 유효 들어 올림 `_has_lifted`
   - 양턱(fixed_jaw + moving_jaw) 동시 접촉 상태에서 밑면 들림 >= 25 mm 가 연속 3 steps 이면 True
   - True 인 동안, 큐브가 바닥에 접촉(밑면 <= 2 mm)한 채 밑면 XY가 목표 밖이면 즉시 False
     (서브스텝마다 평가. 속도·평탄 조건은 리셋 판정에 쓰지 않는다)
2) 안착 술어 2개
   - bottom_xy_inside(): 밑면 4꼭짓점 XY 전체가 50x50 mm 내부
   - resting_on_floor(): 평탄(<= 2 mm) AND 바닥 접촉 AND |v| < 0.02 m/s
3) 완전 해제: 한 스텝의 25 서브스텝 전체에서 로봇-큐브 비접촉 AND gripper 개방각 AND EEF-큐브 >= 35 mm
4) 위 1)~3)이 스텝 종료 시점에 연속 41 steps(첫 충족 시점부터 >= 2.00 s) 충족되면 성공, terminated=True

Action (잠정, Decision Gate 1 결과로 확정): 4D [-1, 1]
   - a[0:3]: TCP 명령 목표 증분 (x, y, z) * action_scale_m
   - a[3]  : 그리퍼 히스테리시스 (> +0.2 닫힘, < -0.2 열림, 그 사이는 직전 래치 유지)
   - pitch 와 wrist_roll 은 config 값으로 고정 (파지~해제 구간 pitch 변경 금지)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import gymnasium as gym
import mujoco
import numpy as np
import yaml

from .kinematics import ARM_JOINTS, ArmKinematics
from .observation import IMAGE_HEIGHT, IMAGE_WIDTH, PickPlaceObservationBuilder
from .reward import get_reward_function

ENVIRONMENT_VERSION = "advanced_pick_place_v0.3_obs29"
ROBOT_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
FUNNEL_STAGES = ("reach", "grasp", "lift", "transport", "release", "hold2s")


def project_directory() -> Path:
    return Path(__file__).resolve().parents[1]


def _object_id(model: mujoco.MjModel, kind: Any, name: str) -> int:
    object_id = int(mujoco.mj_name2id(model, kind, name))
    if object_id < 0:
        raise ValueError(f"MuJoCo model does not contain {name!r}")
    return object_id


class PickPlaceEnv(gym.Env):
    """Gymnasium environment for the Advanced Pick-and-Place task."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        config_path: Optional[str] = None,
        model_path: Optional[str] = None,
        reward_function: Optional[Callable[..., tuple[float, dict[str, float]]]] = None,
        reward_name: Optional[str] = None,
        render_mode: Optional[str] = None,
        physics_override: Optional[dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("render_mode must be None or 'rgb_array'")
        self.render_mode = render_mode
        if reward_function is not None:
            self._reward_function = reward_function
        elif reward_name is not None:
            self._reward_function = get_reward_function(reward_name)
        else:
            self._reward_function = None
        self.environment_version = ENVIRONMENT_VERSION

        self.config_path = Path(config_path or project_directory() / "config.yaml").resolve()
        self.model_path = Path(
            model_path or project_directory() / "models" / "pick_place_scene.xml"
        ).resolve()
        with self.config_path.open("r", encoding="utf-8") as stream:
            self.full_config = yaml.safe_load(stream) or {}
        self.config = self.full_config["task"]

        self.model = mujoco.MjModel.from_xml_path(str(self.model_path))
        self.data = mujoco.MjData(self.model)
        self.kin = ArmKinematics(self.model)

        m = self.model
        self._base_site_id = _object_id(m, mujoco.mjtObj.mjOBJ_SITE, "baseframe")
        self._eef_site_id = _object_id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self._camera_id = _object_id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top_view")
        self._floor_geom_id = _object_id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._object_body_id = _object_id(m, mujoco.mjtObj.mjOBJ_BODY, "object_cube")
        self._object_geom_id = _object_id(m, mujoco.mjtObj.mjOBJ_GEOM, "object_cube_geom")
        object_joint = _object_id(m, mujoco.mjtObj.mjOBJ_JOINT, "object_cube_free")
        self._object_qpos_adr = int(m.jnt_qposadr[object_joint])
        self._object_dof_adr = int(m.jnt_dofadr[object_joint])
        self._apply_physics_config(
            physics_override if physics_override is not None else (self.config.get("physics") or {}))
        self._default_cube_friction = m.geom_friction[self._object_geom_id].copy()
        self._default_cube_mass = float(m.body_mass[self._object_body_id])

        self._joint_ids = np.asarray(
            [_object_id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ROBOT_JOINT_NAMES], dtype=np.int32
        )
        self._joint_qpos_adr = m.jnt_qposadr[self._joint_ids].astype(np.int32)
        self._actuator_ids = np.asarray(
            [_object_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in ROBOT_JOINT_NAMES], dtype=np.int32
        )
        self._arm_act = self._actuator_ids[:4]
        self._roll_act = int(self._actuator_ids[4])
        self._grip_act = int(self._actuator_ids[5])
        self._grip_qadr = int(self._joint_qpos_adr[5])

        # geom masks for contact classification
        base_body = _object_id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        root_of_geom = m.body_rootid[m.geom_bodyid]
        self._robot_geom = root_of_geom == base_body
        names = [m.geom(g).name or "" for g in range(m.ngeom)]
        self._fixed_jaw_geom = np.array([n.startswith("fixed_jaw_collision") for n in names])
        self._moving_jaw_geom = np.array([n.startswith("moving_jaw_collision") for n in names])

        # --- task specification (config.yaml) ---
        self._surface_z = float(self.config["surface_z_m"])
        self._cube_half_size = float(self.config["object"]["half_size_m"])
        self._cube_center_z = self._surface_z + self._cube_half_size + 0.0005
        self._random_yaw = bool(self.config["object"]["initial_yaw_random"])
        self._spawn_x = np.asarray(self.config["spawn_regions"]["object_cube"]["x"], dtype=np.float64)
        self._spawn_y = np.asarray(self.config["spawn_regions"]["object_cube"]["y"], dtype=np.float64)
        self._max_reset_attempts = int(self.config["spawn_regions"]["max_reset_attempts"])

        target_cfg = self.config["target_square"]
        self._target_center_xy = np.asarray(target_cfg["center_xy"], dtype=np.float64)
        self._target_half_size = float(target_cfg["half_size_m"])

        ep = self.config["episode"]
        self._frame_skip = int(ep["frame_skip"])
        self._dt_step = float(m.opt.timestep) * self._frame_skip
        self._max_time_s = float(ep["max_time_s"])
        self._max_steps = int(np.floor(self._max_time_s / self._dt_step + 1e-9))
        self._hold_duration_s = float(ep["hold_duration_s"])
        # step-end evaluation: first satisfied step + 40 more steps => >= 2.00 s
        self._hold_required_steps = int(np.ceil(self._hold_duration_s / self._dt_step - 1e-9)) + 1
        self._settle_substeps = int(ep.get("reset_settle_substeps", 50))

        jd = self.config["judge"]
        self._lift_threshold_m = float(jd["lift_height_m"])
        self._lift_consecutive = int(jd["lift_consecutive_steps"])
        self._surface_rest_tol_m = float(jd["surface_rest_tolerance_m"])
        self._rest_speed = float(jd["rest_speed_mps"])
        self._release_open_rad = float(jd["release_open_rad"])
        self._release_sep_m = float(jd["release_separation_m"])
        self._reach_m = float(jd["funnel_reach_m"])
        self._transport_lift_m = float(jd["funnel_transport_lift_m"])
        self._transport_xy_m = float(jd["funnel_transport_xy_m"])

        ctl = self.config["control"]
        self._pitch_deg = float(ctl["pitch_deg"])
        self._wrist_roll = float(np.radians(ctl["wrist_roll_deg"]))
        self._action_scale = np.asarray(ctl["action_scale_m"], dtype=np.float64)
        self._grip_open = float(ctl["gripper_open_rad"])
        self._grip_close = float(ctl["gripper_close_rad"])
        self._grip_hyst = float(ctl["gripper_hysteresis"])
        ws = ctl["tcp_workspace"]
        self._ws_low = np.array([ws["x"][0], ws["y"][0], self._surface_z + ws["z_above_surface"][0]])
        self._ws_high = np.array([ws["x"][1], ws["y"][1], self._surface_z + ws["z_above_surface"][1]])
        self._max_target_lead = float(ctl["max_target_lead_m"])
        self._ik_max_err = float(ctl["ik_max_error_m"])
        self._initial_tcp = np.asarray(ctl["initial_tcp"], dtype=np.float64)

        self.metadata = {**self.metadata, "render_fps": max(1, int(round(1.0 / self._dt_step)))}

        self._joint_ranges = m.jnt_range[self._joint_ids].copy()
        self._observation_builder = PickPlaceObservationBuilder(
            joint_ranges=self._joint_ranges,
            ws_low=self._ws_low,
            ws_high=self._ws_high,
        )
        self.observation_space = self._observation_builder.space
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        # initial joint configuration from IK (ready pose, empty open gripper)
        ik = self.kin.solve(self._initial_tcp, self._pitch_deg, np.array([0.0, -0.77, 1.52, 0.0]),
                            wrist_roll=self._wrist_roll, gripper=self._grip_open)
        if not ik.converged:
            raise RuntimeError(f"initial pose IK failed: {ik}")
        self._initial_qpos = np.concatenate([ik.qpos, [self._wrist_roll, self._grip_open]])

        self._spawn_rng = np.random.default_rng()
        self._dr_rng = np.random.default_rng()
        self._renderer: Optional[mujoco.Renderer] = None
        self._reset_episode_state()

    def set_pitch(self, pitch_deg: float) -> None:
        """Change the fixed approach pitch (Decision Gate experiments) and recompute the ready pose."""
        ik = self.kin.solve(self._initial_tcp, pitch_deg, np.array([0.0, -0.77, 1.52, 0.0]),
                            wrist_roll=self._wrist_roll, gripper=self._grip_open)
        if not ik.converged:
            raise RuntimeError(f"initial pose IK failed for pitch {pitch_deg}: {ik}")
        self._pitch_deg = float(pitch_deg)
        self._initial_qpos = np.concatenate([ik.qpos, [self._wrist_roll, self._grip_open]])

    def _apply_physics_config(self, cfg: dict[str, Any]) -> None:
        """Runtime contact/actuator settings (provided model XML files stay untouched)."""
        m = self.model
        grip_act = _object_id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "gripper")
        if cfg.get("gripper_force_limit_nm") is not None:
            f = float(cfg["gripper_force_limit_nm"])
            m.actuator_forcerange[grip_act] = (-f, f)
        if cfg.get("cone") == "elliptic":
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        if cfg.get("impratio") is not None:
            m.opt.impratio = float(cfg["impratio"])
        if cfg.get("cube_solref") is not None:
            m.geom_solref[self._object_geom_id] = cfg["cube_solref"]
        if cfg.get("cube_solimp") is not None:
            m.geom_solimp[self._object_geom_id, :3] = cfg["cube_solimp"]

    # ------------------------------------------------------------------ state
    def _reset_episode_state(self) -> None:
        self._elapsed_steps = 0
        self._has_lifted = False
        self._lift_count = 0
        self._hold_steps = 0
        self._grip_latch_closed = False
        self._tcp_target = self._initial_tcp.copy()
        self._max_lift_m = 0.0
        self._funnel = {k: False for k in FUNNEL_STAGES}
        self._first_step = {k: None for k in FUNNEL_STAGES}
        self._lift_reset_count = 0
        self._termination_reason = ""
        self._spawn = (float("nan"), float("nan"), float("nan"))
        self._step_contacts = self._empty_contacts()
        self._ik_rejected = False
        self._previous_action = np.zeros(4, dtype=np.float64)

    @staticmethod
    def _empty_contacts() -> dict[str, bool]:
        return {"robot_any": False, "robot_end": False, "fixed_end": False, "moving_end": False,
                "floor_end": False}

    # --------------------------------------------------------- coordinates
    def _base_rotation(self) -> np.ndarray:
        return np.asarray(self.data.site_xmat[self._base_site_id]).reshape(3, 3)

    def _base_to_world(self, point: np.ndarray) -> np.ndarray:
        return np.asarray(self.data.site_xpos[self._base_site_id]) + self._base_rotation() @ np.asarray(point, dtype=np.float64)

    def _world_to_base(self, point: np.ndarray) -> np.ndarray:
        return self._base_rotation().T @ (np.asarray(point, dtype=np.float64) - np.asarray(self.data.site_xpos[self._base_site_id]))

    def cube_position(self) -> np.ndarray:
        return self._world_to_base(self.data.xpos[self._object_body_id])

    def cube_velocity(self) -> np.ndarray:
        return np.array(self.data.qvel[self._object_dof_adr:self._object_dof_adr + 3])

    def cube_yaw(self) -> float:
        rot = np.asarray(self.data.xmat[self._object_body_id]).reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def eef_position(self) -> np.ndarray:
        return self._world_to_base(self.data.site_xpos[self._eef_site_id])

    @property
    def tcp_target(self) -> np.ndarray:
        return self._tcp_target.copy()

    @property
    def dt(self) -> float:
        return self._dt_step

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def hold_required_steps(self) -> int:
        return self._hold_required_steps

    def cube_corners_base(self) -> np.ndarray:
        center_w = np.asarray(self.data.geom_xpos[self._object_geom_id])
        rot_w = np.asarray(self.data.geom_xmat[self._object_geom_id]).reshape(3, 3)
        h = self._cube_half_size
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
        corners_w = center_w + (signs * h) @ rot_w.T
        return np.array([self._world_to_base(p) for p in corners_w])

    # ------------------------------------------------------ success predicates
    def cube_bottom_above_surface(self) -> float:
        return float(np.min(self.cube_corners_base()[:, 2]) - self._surface_z)

    def _bottom_corners(self) -> np.ndarray:
        corners = self.cube_corners_base()
        return corners[np.argsort(corners[:, 2])[:4]]

    def bottom_xy_inside(self) -> bool:
        """밑면 4꼭짓점 XY 전체가 목표 정사각형 내부 (기하 조건만)."""
        b = self._bottom_corners()
        dx = np.abs(b[:, 0] - self._target_center_xy[0])
        dy = np.abs(b[:, 1] - self._target_center_xy[1])
        return bool(np.all(dx <= self._target_half_size) and np.all(dy <= self._target_half_size))

    def _contacts_now(self) -> dict[str, bool]:
        d = self.data
        out = {"robot": False, "fixed": False, "moving": False, "floor": False}
        n = int(d.ncon)
        if n == 0:
            return out
        g = d.contact.geom[:n]
        cube = self._object_geom_id
        rows1 = g[:, 0] == cube
        rows2 = g[:, 1] == cube
        if not (rows1.any() or rows2.any()):
            return out
        other = np.concatenate([g[rows1, 1], g[rows2, 0]])
        out["floor"] = bool(np.any(other == self._floor_geom_id))
        out["robot"] = bool(np.any(self._robot_geom[other]))
        out["fixed"] = bool(np.any(self._fixed_jaw_geom[other]))
        out["moving"] = bool(np.any(self._moving_jaw_geom[other]))
        return out

    def is_cube_touching_robot(self) -> bool:
        return self._contacts_now()["robot"]

    def is_cube_touching_floor(self) -> bool:
        return self._contacts_now()["floor"]

    def is_both_jaws_touching(self) -> bool:
        c = self._contacts_now()
        return c["fixed"] and c["moving"]

    def resting_on_floor(self) -> bool:
        """평탄(<= 2 mm) AND 바닥 접촉 AND |v| < 0.02 m/s."""
        b = self._bottom_corners()
        flat = float(np.max(b[:, 2]) - self._surface_z) <= self._surface_rest_tol_m
        return bool(flat and self.is_cube_touching_floor()
                    and float(np.linalg.norm(self.cube_velocity())) < self._rest_speed)

    def is_fully_released(self) -> bool:
        """스텝 전체 서브스텝 비접촉 AND 개방각 AND EEF-큐브 이격."""
        opened = float(self.data.qpos[self._grip_qadr]) >= self._release_open_rad
        sep = float(np.linalg.norm(self.eef_position() - self.cube_position())) >= self._release_sep_m
        return bool((not self._step_contacts["robot_any"]) and opened and sep)

    def is_bottom_inside_target_square(self) -> bool:
        """Backward-compatible: bottom_xy_inside AND resting_on_floor."""
        return self.bottom_xy_inside() and self.resting_on_floor()

    # ------------------------------------------------------------------- reset
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        super().reset(seed=seed)
        options = options or {}
        if seed is not None:
            # spawn 과 DR 의 RNG 분리: DR ON/OFF 와 무관하게 Seed -> 배치가 동일
            self._spawn_rng = np.random.default_rng(seed)
            self._dr_rng = np.random.default_rng([seed, 1])
        self._reset_episode_state()
        m, d = self.model, self.data

        # domain parameters (DR hook: 현재는 명목값 또는 options 지정값)
        fr = options.get("cube_friction")
        m.geom_friction[self._object_geom_id] = self._default_cube_friction
        if fr is not None:
            m.geom_friction[self._object_geom_id, 0] = float(fr)
        m.body_mass[self._object_body_id] = float(options.get("cube_mass", self._default_cube_mass))

        for _ in range(self._max_reset_attempts):
            mujoco.mj_resetData(m, d)
            d.qpos[self._joint_qpos_adr] = self._initial_qpos
            d.ctrl[self._actuator_ids] = self._initial_qpos
            mujoco.mj_forward(m, d)
            sx = float(self._spawn_rng.uniform(*self._spawn_x))
            sy = float(self._spawn_rng.uniform(*self._spawn_y))
            syaw = float(self._spawn_rng.uniform(-np.pi, np.pi)) if self._random_yaw else 0.0
            if "cube_xy" in options:
                sx, sy = (float(v) for v in options["cube_xy"])
            if "cube_yaw" in options:
                syaw = float(options["cube_yaw"])
            world = self._base_to_world(np.array([sx, sy, self._cube_center_z]))
            hy = 0.5 * syaw
            d.qpos[self._object_qpos_adr:self._object_qpos_adr + 7] = (
                world[0], world[1], world[2], np.cos(hy), 0.0, 0.0, np.sin(hy))
            d.qvel[self._object_dof_adr:self._object_dof_adr + 6] = 0.0
            mujoco.mj_forward(m, d)
            if not self.is_cube_touching_robot():
                break
            if "cube_xy" in options:
                raise RuntimeError("requested cube pose touches the robot at reset")
        else:
            raise RuntimeError("Could not sample a collision-free Advanced reset.")

        for _ in range(self._settle_substeps):  # 큐브 0.5 mm 낙하·팔 처짐 안정화
            mujoco.mj_step(m, d)
        mujoco.mj_forward(m, d)
        if self.is_cube_touching_robot():
            raise RuntimeError("robot touches the cube after settling")
        d.time = 0.0
        self._tcp_target = self.eef_position().copy()
        self._spawn = (sx, sy, syaw)
        self._observation_builder.reset()
        obs = self._build_observation()
        return obs, self._build_info(success=False, failure=False, failure_reason="")

    # ------------------------------------------------------------------ action
    def _apply_action(self, action: np.ndarray) -> None:
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        tcp_now = self.eef_position()
        target = np.clip(self._tcp_target + a[:3] * self._action_scale, self._ws_low, self._ws_high)
        lead = target - tcp_now
        dist = float(np.linalg.norm(lead))
        if dist > self._max_target_lead:  # 접촉으로 막힌 경우 명령 목표가 멀리 달아나지 않게 제한
            target = tcp_now + lead * (self._max_target_lead / dist)
        q_arm = self.data.qpos[self._joint_qpos_adr[:4]].copy()
        self._ik_rejected = True
        for frac in (1.0, 0.5, 0.25):  # 도달 불가 시 보폭을 줄여 재시도
            t = self._tcp_target + frac * (target - self._tcp_target)
            ik = self.kin.solve(t, self._pitch_deg, q_arm, wrist_roll=self._wrist_roll)
            if ik.pos_err_m <= self._ik_max_err:
                self._tcp_target = t
                self.data.ctrl[self._arm_act] = ik.qpos
                self._ik_rejected = False
                break
        if a[3] > self._grip_hyst:
            self._grip_latch_closed = True
        elif a[3] < -self._grip_hyst:
            self._grip_latch_closed = False
        self.data.ctrl[self._roll_act] = self._wrist_roll
        self.data.ctrl[self._grip_act] = self._grip_close if self._grip_latch_closed else self._grip_open

    def _failure_state(self) -> tuple[bool, str]:
        p = self.cube_position()
        if p[2] < self._surface_z - 0.02 or abs(p[1]) > 0.25 or not (0.05 < p[0] < 0.55):
            return True, "cube_out_of_workspace"
        return False, ""

    def _build_observation(self) -> np.ndarray:
        eef = self.eef_position()
        cube = self.cube_position()
        return self._observation_builder.build({
            "joint_qpos": self.data.qpos[self._joint_qpos_adr],
            "eef_xyz": eef,
            "tcp_target": self._tcp_target,
            "cube_xy": cube[:2],
            "target_xy": self._target_center_xy,
            "cube_yaw": self.cube_yaw(),
            "previous_action": self._previous_action,
            "grip_latch_closed": self._grip_latch_closed,
            "eef_z_above_surface": float(eef[2] - self._surface_z),
        })

    def _reward_snapshot(self) -> dict[str, Any]:
        eef = self.eef_position()
        cube = self.cube_position()
        return {
            "dist_eef_cube": float(np.linalg.norm(eef - cube)),
            "dist_cube_target_xy": float(np.linalg.norm(cube[:2] - self._target_center_xy)),
            "cube_bottom_above": self.cube_bottom_above_surface(),
            "has_lifted": bool(self._has_lifted),
            "lift_reset_count": int(self._lift_reset_count),
            "both_jaws": bool(self.is_both_jaws_touching()),
            "cube_touching_robot": bool(self.is_cube_touching_robot()),
            "bottom_xy_inside": bool(self.bottom_xy_inside()),
            "resting_on_floor": bool(self.resting_on_floor()),
            "is_fully_released": bool(self.is_fully_released()),
            "gripper_qpos": float(self.data.qpos[self._grip_qadr]),
            "hold_ratio": float(self._hold_steps) / float(max(1, self._hold_required_steps)),
        }

    # -------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float64).reshape(4), -1.0, 1.0)
        before = self._reward_snapshot() if self._reward_function is not None else None
        self._apply_action(a)
        self._previous_action = a.copy()
        return self._simulate_and_judge(a, before=before)

    def step_ctrl(self, ctrl: dict[str, float]):
        """Test helper: set raw actuator targets for this step (bypasses IK/action)."""
        before = self._reward_snapshot() if self._reward_function is not None else None
        for name, v in ctrl.items():
            self.data.ctrl[self.model.actuator(name).id] = v
        return self._simulate_and_judge(np.zeros(4), before=before)

    def _simulate_and_judge(self, action: np.ndarray, before: Optional[dict[str, Any]] = None):
        m, d = self.model, self.data
        robot_any = False
        for _ in range(self._frame_skip):
            mujoco.mj_step(m, d)
            c = self._contacts_now()
            robot_any = robot_any or c["robot"]
            # 밀기 우회 차단: 들린 뒤 목표 밖 바닥 접촉은 서브스텝 단위로 즉시 리셋
            if self._has_lifted and c["floor"]:
                if self.cube_bottom_above_surface() <= self._surface_rest_tol_m and not self.bottom_xy_inside():
                    self._has_lifted = False
                    self._lift_count = 0
                    self._lift_reset_count += 1
        mujoco.mj_forward(m, d)
        c = self._contacts_now()
        self._step_contacts = {"robot_any": robot_any, "robot_end": c["robot"], "fixed_end": c["fixed"],
                               "moving_end": c["moving"], "floor_end": c["floor"]}
        self._elapsed_steps += 1
        self._update_judgment()

        success = self._hold_steps >= self._hold_required_steps
        failure, failure_reason = self._failure_state()
        terminated = bool(success or failure)
        truncated = bool((not terminated) and self._elapsed_steps >= self._max_steps)
        if success:
            self._termination_reason = "success"
        elif failure:
            self._termination_reason = failure_reason
        elif truncated:
            self._termination_reason = "timeout"

        reward, terms = 0.0, {}
        if self._reward_function is not None:
            after = self._reward_snapshot()
            reward, terms = self._reward_function(
                before=before if before is not None else after,
                after=after,
                action=action,
                success=success,
                failure=failure,
                env=self,
            )
        obs = self._build_observation()
        info = self._build_info(success=success, failure=failure, failure_reason=failure_reason)
        info["reward_terms"] = terms
        return obs, float(reward), terminated, truncated, info

    def _update_judgment(self) -> None:
        bottom = self.cube_bottom_above_surface()
        self._max_lift_m = max(self._max_lift_m, bottom)
        sc = self._step_contacts
        both_jaws = sc["fixed_end"] and sc["moving_end"]

        if not self._has_lifted:
            if both_jaws and bottom >= self._lift_threshold_m:
                self._lift_count += 1
                if self._lift_count >= self._lift_consecutive:
                    self._has_lifted = True
            else:
                self._lift_count = 0

        inside = self.bottom_xy_inside()
        resting = self.resting_on_floor()
        released = self.is_fully_released()
        if self._has_lifted and inside and resting and released:
            self._hold_steps += 1
        else:
            self._hold_steps = 0

        # monotone funnel (stage k counts only after stage k-1)
        cube = self.cube_position()
        cond = {
            "reach": float(np.linalg.norm(self.eef_position() - cube)) <= self._reach_m,
            "grasp": both_jaws,
            "lift": self._has_lifted,
            "transport": self._has_lifted and bottom >= self._transport_lift_m
            and float(np.linalg.norm(cube[:2] - self._target_center_xy)) <= self._transport_xy_m,
            "release": self._has_lifted and inside and resting and released,
            "hold2s": self._hold_steps >= self._hold_required_steps,
        }
        prev_ok = True
        for k in FUNNEL_STAGES:
            if not self._funnel[k] and prev_ok and cond[k]:
                self._funnel[k] = True
                self._first_step[k] = self._elapsed_steps
            prev_ok = self._funnel[k]

    def _build_info(self, *, success: bool, failure: bool, failure_reason: str) -> dict[str, Any]:
        hold_elapsed = max(0, self._hold_steps - 1) * self._dt_step
        return {
            "environment_version": self.environment_version,
            "is_success": bool(success),
            "is_failure": bool(failure),
            "failure_reason": failure_reason,
            "termination_reason": self._termination_reason,
            "elapsed_steps": int(self._elapsed_steps),
            "elapsed_time_s": float(self._elapsed_steps * self._dt_step),
            "spawn_x": self._spawn[0], "spawn_y": self._spawn[1], "spawn_yaw": self._spawn[2],
            "has_lifted": bool(self._has_lifted),
            "lift_reset_count": int(self._lift_reset_count),
            "max_lift_m": float(self._max_lift_m),
            "bottom_xy_inside": bool(self.bottom_xy_inside()),
            "resting_on_floor": bool(self.resting_on_floor()),
            "cube_touching_robot": bool(self.is_cube_touching_robot()),
            "both_jaws_touching": bool(self.is_both_jaws_touching()),
            "gripper_qpos": float(self.data.qpos[self._grip_qadr]),
            "gripper_latch_closed": bool(self._grip_latch_closed),
            "hold_steps": int(self._hold_steps),
            "hold_elapsed_s": float(hold_elapsed),
            "funnel": dict(self._funnel),
            "funnel_first_step": dict(self._first_step),
            "cube_position": self.cube_position().copy(),
            "cube_yaw": self.cube_yaw(),
            "eef_position": self.eef_position().copy(),
            "tcp_target": self._tcp_target.copy(),
            "ik_rejected": bool(self._ik_rejected),
            "cube_bottom_above_surface": self.cube_bottom_above_surface(),
        }

    # ------------------------------------------------------------------ render
    def render_camera(self, camera_name: str = "top_view") -> Optional[np.ndarray]:
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
        option = mujoco.MjvOption()
        option.geomgroup[4] = 1
        self._renderer.update_scene(self.data, camera=camera_name, scene_option=option)
        return self._renderer.render().copy()

    def render(self) -> Optional[np.ndarray]:
        return self.render_camera("top_view")

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
