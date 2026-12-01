"""Training-only mixed-stage start states (no scripted policy involved).

Pure SAC without demonstrations rarely discovers "close the gripper around the cube".
During training some episodes therefore start from later stages of the task:

    pre_grasp     open gripper hovering 3-6 cm above the cube
    grasped       cube already held 3-6 cm above the table near its spawn
    above_target  cube held 2-5 cm above the target square

States are created by teleporting the arm with IK, placing the cube between the jaws,
closing the gripper while the cube is pinned, then releasing the pin and letting physics
settle. Every state is validated; failures fall back to the normal ready start.
Evaluation never uses these states.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import mujoco
import numpy as np

from .kinematics import CUBE_HALF, SURFACE_Z, TARGET_XY, yaw_mod_90

if TYPE_CHECKING:
    from .env import PickPlace10HzEnv


def apply_start_state(env: "PickPlace10HzEnv", kind: str, rng: np.random.Generator) -> bool:
    """Try to put `env` into a `kind` start state. Returns False (ready scene restored) on failure."""
    cfg = env.cfg["start_states"]
    builders = {"pre_grasp": _try_pre_grasp, "grasped": _try_grasped, "above_target": _try_above_target}
    if kind not in builders:
        raise KeyError(kind)
    for attempt in range(int(cfg["max_attempts"])):
        if attempt > 0:
            env.place_ready_scene()
        if builders[kind](env, rng, cfg):
            env.data.time = 0.0
            return True
    env.place_ready_scene()
    return False


# ----------------------------------------------------------------- helpers
def _grasp_pose(env, cube_xyz: np.ndarray, cube_yaw: float, pitch: float, offset: float) -> Optional[np.ndarray]:
    """Arm joints placing the jaw closing axis on a cube face normal, gripperframe `offset` before center."""
    kin = env.kin
    p_pan = kin.p_pan
    q0 = float(-np.arctan2(cube_xyz[1] - p_pan[1], cube_xyz[0] - p_pan[0]))
    q5 = None
    for _ in range(4):
        q4 = kin.roll_for_closing_yaw(q0, pitch, yaw_mod_90(cube_yaw))
        c = kin.closing_axis_world(q0, pitch, q4)
        tcp = cube_xyz - offset * c
        q5 = kin.solve_nearest(tcp, pitch, q4, env.q_ready, min_wrist_z=float(env.cfg["shield"]["min_wrist_z"]))
        if q5 is None:
            return None
        q0 = float(q5[0])
    return q5


def _inside_shield_box(env, q: np.ndarray) -> bool:
    """A start command must lie inside the shield boxes, otherwise a = 0 would move it."""
    s = env.cfg["shield"]
    tcp = env.kin.fk_tcp(q)
    pitch = np.degrees(env.kin.pitch_of(q))
    z_lo, z_hi = SURFACE_Z + s["z_offset"][0], SURFACE_Z + s["z_offset"][1]
    return bool(
        s["x"][0] <= tcp[0] <= s["x"][1]
        and s["y"][0] <= tcp[1] <= s["y"][1]
        and z_lo <= tcp[2] <= z_hi
        and s["pitch_deg"][0] <= pitch <= s["pitch_deg"][1]
        and s["q4"][0] <= q[4] <= s["q4"][1]
        and s["grip"][0] <= q[5] <= s["grip"][1]
    )


def _pitch_candidates(rng: np.random.Generator, lo_deg: float, hi_deg: float) -> list[float]:
    first = float(rng.uniform(lo_deg, hi_deg))
    rest = [p for p in np.arange(hi_deg, lo_deg - 1e-9, -2.0) if abs(p - first) > 1e-6]
    return [np.radians(first)] + [np.radians(float(p)) for p in rest]


def _robot_clean(env) -> bool:
    c = env.mon.contacts(env.data)
    return not (c["robot_obstacle"] or c["robot_floor"])


# ------------------------------------------------------------------ builders
def _try_pre_grasp(env, rng: np.random.Generator, cfg: dict) -> bool:
    sc = cfg["pre_grasp"]
    cube = env.mon.cube_pos(env.data)
    cube_yaw = env.mon.cube_yaw(env.data)
    off = float(sc["xy_offset_m"])
    h = float(rng.uniform(*sc["height_m"]))
    target = np.array(
        [
            cube[0] + rng.uniform(-off, off),
            cube[1] + rng.uniform(-off, off),
            SURFACE_Z + 2.0 * CUBE_HALF + h,
        ]
    )
    yaw = cube_yaw + np.radians(rng.uniform(-sc["yaw_noise_deg"], sc["yaw_noise_deg"]))
    grip = float(env.cfg["task"]["ready_grip"])
    for pitch in _pitch_candidates(rng, *sc["pitch_deg"]):
        q5 = _grasp_pose(env, target, yaw, pitch, offset=0.0)
        if q5 is None:
            continue
        q = np.concatenate([q5, [grip]])
        if not _inside_shield_box(env, q):
            continue
        cube_before = env.mon.cube_pos(env.data)
        env.set_robot_config(q)
        mujoco.mj_forward(env.model, env.data)
        env.settle(int(cfg["settle_substeps"]))
        c = env.mon.contacts(env.data)
        moved = float(np.linalg.norm(env.mon.cube_pos(env.data)[:2] - cube_before[:2]))
        return bool(not c["robot_cube"] and _robot_clean(env) and moved < 1e-3)
    return False


def _held_state(env, rng: np.random.Generator, cfg: dict, cube_xyz: np.ndarray, cube_yaw: float,
                pitch_range: tuple[float, float]) -> bool:
    offset = float(cfg["grasp_offset_m"])
    g_close = float(cfg["grip_close_cmd"])
    g_open = float(cfg["grip_preopen"])
    for pitch in _pitch_candidates(rng, *pitch_range):
        q5 = _grasp_pose(env, cube_xyz, cube_yaw, pitch, offset)
        if q5 is None:
            continue
        q_closed = np.concatenate([q5, [g_close]])
        if not _inside_shield_box(env, q_closed):
            continue

        # Arm at the grasp pose with the gripper pre-opened; cube between the jaws.
        env.set_robot_config(np.concatenate([q5, [g_open]]))
        c_axis = env.kin.closing_axis_world(float(q5[0]), env.kin.pitch_of(q5), float(q5[4]))
        center = env.kin.fk_tcp(q5) + offset * c_axis
        env.set_cube_pose(center[0], center[1], center[2], cube_yaw)
        pinned = env.data.qpos[env.mon.cube_qadr : env.mon.cube_qadr + 7].copy()

        q_phys = env.phys_from_meas(q_closed)
        env.data.ctrl[env.act_ids] = np.clip(q_phys, env.ctrl_lo, env.ctrl_hi)
        mujoco.mj_forward(env.model, env.data)
        for _ in range(int(cfg["pin_substeps"])):
            env.data.qpos[env.mon.cube_qadr : env.mon.cube_qadr + 7] = pinned
            env.data.qvel[env.mon.cube_dadr : env.mon.cube_dadr + 6] = 0.0
            mujoco.mj_step(env.model, env.data)
        env.settle(int(cfg["settle_substeps"]))

        env.init_command(q_closed)
        c = env.mon.contacts(env.data)
        h = env.mon.cube_bottom_above_surface(env.data)
        return bool(c["fixed"] and c["moving"] and h >= float(cfg["min_hold_height_m"]) and _robot_clean(env))
    return False


def _try_grasped(env, rng: np.random.Generator, cfg: dict) -> bool:
    sc = cfg["grasped"]
    sx, sy, syaw = env.spawn
    off = float(sc["xy_offset_m"])
    h = float(rng.uniform(*sc["height_m"]))
    cube_xyz = np.array([sx + rng.uniform(-off, off), sy + rng.uniform(-off, off), SURFACE_Z + CUBE_HALF + h])
    return _held_state(env, rng, cfg, cube_xyz, syaw, tuple(sc["pitch_deg"]))


def _try_above_target(env, rng: np.random.Generator, cfg: dict) -> bool:
    sc = cfg["above_target"]
    off = float(sc["xy_offset_m"])
    h = float(rng.uniform(*sc["height_m"]))
    cube_xyz = np.array(
        [TARGET_XY[0] + rng.uniform(-off, off), TARGET_XY[1] + rng.uniform(-off, off), SURFACE_Z + CUBE_HALF + h]
    )
    cube_yaw = float(rng.uniform(-np.pi, np.pi))
    return _held_state(env, rng, cfg, cube_xyz, cube_yaw, tuple(sc["pitch_deg"]))
