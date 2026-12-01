"""Scene monitor: exact contact / geometry / monitor-clearance queries on a MuJoCo state.

Copied from phase1/kinematics_6d.py (SceneMonitor) with identical semantics, plus:
  * resting_on_floor(data, contacts=None)  -> reuse precomputed contacts
  * bottom_xy_inside / tcp_pos / cube_pos helpers
  * MonitorClearance: monitor clearance of a *commanded* joint configuration (scratch MjData)
"""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np

from pure_rl.kinematics import (
    CUBE_HALF,
    JOINT_NAMES,
    SURFACE_Z,
    TARGET_HALF,
    TARGET_XY,
)

# Contact flag bits (see SceneMonitor._build_pair_table)
_FIXED, _MOVING, _ROBOT_CUBE, _CUBE_FLOOR = 1, 2, 4, 8
_ROBOT_OBST, _ROBOT_FLOOR, _MONITOR = 16, 32, 64


def bits_to_contacts(bits: int) -> dict[str, bool]:
    return {
        "fixed": bool(bits & _FIXED),
        "moving": bool(bits & _MOVING),
        "robot_cube": bool(bits & _ROBOT_CUBE),
        "cube_floor": bool(bits & _CUBE_FLOOR),
        "robot_floor": bool(bits & _ROBOT_FLOOR),
        "robot_obstacle": bool(bits & _ROBOT_OBST),
        "monitor_hit": bool(bits & _MONITOR),
    }


class SceneMonitor:
    """Exact contact, geometry, monitor-clearance, and TERM_PROJECT Advanced success evaluator."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.cube_gid = int(model.geom("object_cube_geom").id)
        self.cube_bid = int(model.body("object_cube").id)
        self.floor_gid = int(model.geom("floor").id)
        self.monitor_gid = int(model.geom("monitor_collision").id)
        self.sid_tcp = int(model.site("gripperframe").id)
        cube_jid = int(model.joint("object_cube_free").id)
        self.cube_qadr = int(model.jnt_qposadr[cube_jid])
        self.cube_dadr = int(model.jnt_dofadr[cube_jid])

        base_bid = int(model.body("base").id)
        root_of_geom = model.body_rootid[model.geom_bodyid]
        self.is_robot = root_of_geom == base_bid
        names = [model.geom(g).name or "" for g in range(model.ngeom)]
        self.is_fixed_jaw = np.array([n.startswith("fixed_jaw_collision") for n in names])
        self.is_moving_jaw = np.array([n.startswith("moving_jaw_collision") for n in names])
        self.is_env_obstacle = np.array([
            n in ("floor", "monitor_collision", "frame_x_near", "frame_x_far",
                  "frame_y_positive", "frame_y_negative", "rear_pillar_collision",
                  "upper_frame_collision", "black_basket_collision", "white_basket_collision")
            for n in names
        ])

        # Precompute outer envelope points per robot body for exact monitor AABB clearance
        robot_col_gids = [
            g for g in range(model.ngeom)
            if self.is_robot[g] and model.geom_group[g] == 3 and model.geom_bodyid[g] != base_bid
        ]
        dirs = np.array([
            [dx, dy, dz]
            for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
            if not (dx == 0 and dy == 0 and dz == 0)
        ], dtype=np.float64)
        body_pts_map: dict[int, list[np.ndarray]] = {}
        for g in robot_col_gids:
            bid = int(model.geom_bodyid[g])
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = int(model.geom_dataid[g])
                vadr = int(model.mesh_vertadr[mid])
                vnum = int(model.mesh_vertnum[mid])
                verts = model.mesh_vert[vadr : vadr + vnum]
                gmat = np.zeros(9, dtype=np.float64)
                mujoco.mju_quat2Mat(gmat, model.geom_quat[g])
                pts_b = verts @ gmat.reshape(3, 3).T + model.geom_pos[g]
                idx = np.unique(np.argmax(pts_b @ dirs.T, axis=0))
                body_pts_map.setdefault(bid, []).append(pts_b[idx])
        # All envelope points stacked once so clearance is a single vectorized query.
        self._pt_local = np.vstack([np.unique(np.vstack(p), axis=0) for p in body_pts_map.values()])
        self._pt_bid = np.concatenate(
            [np.full(len(np.unique(np.vstack(p), axis=0)), bid) for bid, p in body_pts_map.items()]
        )

        d0 = mujoco.MjData(model)
        mujoco.mj_forward(model, d0)
        mon_pos = d0.geom_xpos[self.monitor_gid].copy()
        mon_sz = model.geom_size[self.monitor_gid].copy()
        self._mon_min = mon_pos - mon_sz
        self._mon_max = mon_pos + mon_sz

        self._pair_bits = self._build_pair_table(model.ngeom)

    # ------------------------------------------------------------------ contacts
    def _build_pair_table(self, ngeom: int) -> np.ndarray:
        """(ngeom, ngeom) table of contact flag bits, so contacts() is one gather + OR-reduce."""
        t = np.zeros((ngeom, ngeom), dtype=np.uint8)
        for o in range(ngeom):
            if o == self.cube_gid:
                continue
            bits = 0
            if self.is_fixed_jaw[o]:
                bits |= _FIXED
            if self.is_moving_jaw[o]:
                bits |= _MOVING
            if self.is_robot[o]:
                bits |= _ROBOT_CUBE
            if o == self.floor_gid:
                bits |= _CUBE_FLOOR
            t[self.cube_gid, o] |= bits
            t[o, self.cube_gid] |= bits
        robots = np.flatnonzero(self.is_robot)
        for o in np.flatnonzero(self.is_env_obstacle):
            bits = _ROBOT_OBST
            if o == self.floor_gid:
                bits |= _ROBOT_FLOOR
            if o == self.monitor_gid:
                bits |= _MONITOR
            t[robots, o] |= bits
            t[o, robots] |= bits
        return t

    def contact_bits(self, data: mujoco.MjData) -> int:
        n = int(data.ncon)
        if n == 0:
            return 0
        g = data.contact.geom[:n]
        return int(np.bitwise_or.reduce(self._pair_bits[g[:, 0], g[:, 1]]))

    def contacts(self, data: mujoco.MjData) -> dict[str, bool]:
        return bits_to_contacts(self.contact_bits(data))

    # ------------------------------------------------------------------ cube geometry
    def cube_corners(self, data: mujoco.MjData) -> np.ndarray:
        center = data.geom_xpos[self.cube_gid]
        rot = data.geom_xmat[self.cube_gid].reshape(3, 3)
        signs = np.array(
            [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)],
            dtype=np.float64,
        )
        return center + (signs * CUBE_HALF) @ rot.T

    def cube_bottom_corners(self, data: mujoco.MjData) -> np.ndarray:
        c = self.cube_corners(data)
        return c[np.argsort(c[:, 2])[:4]]

    def cube_bottom_above_surface(self, data: mujoco.MjData) -> float:
        return float(np.min(self.cube_corners(data)[:, 2]) - SURFACE_Z)

    def cube_yaw(self, data: mujoco.MjData) -> float:
        rot = data.xmat[self.cube_bid].reshape(3, 3)
        return float(np.arctan2(rot[1, 0], rot[0, 0]))

    def cube_speed(self, data: mujoco.MjData) -> float:
        return float(np.linalg.norm(data.qvel[self.cube_dadr : self.cube_dadr + 3]))

    def target_margin_mm(self, data: mujoco.MjData) -> float:
        b = self.cube_bottom_corners(data)
        mx = TARGET_HALF - np.abs(b[:, 0] - TARGET_XY[0])
        my = TARGET_HALF - np.abs(b[:, 1] - TARGET_XY[1])
        return float(min(np.min(mx), np.min(my)) * 1000.0)

    def bottom_xy_inside(self, data: mujoco.MjData) -> bool:
        """All four bottom corners lie inside the 50 x 50 mm target square."""
        return bool(self.target_margin_mm(data) >= 0.0)

    def resting_on_floor(
        self, data: mujoco.MjData, contacts: Optional[dict] = None
    ) -> bool:
        b = self.cube_bottom_corners(data)
        flat = float(np.max(b[:, 2]) - SURFACE_Z) <= 0.002
        if not flat:
            return False
        c = contacts if contacts is not None else self.contacts(data)
        return bool(c["cube_floor"] and self.cube_speed(data) < 0.02)

    # ------------------------------------------------------------------ positions
    def tcp_pos(self, data: mujoco.MjData) -> np.ndarray:
        return np.array(data.site_xpos[self.sid_tcp], dtype=np.float64)

    def cube_pos(self, data: mujoco.MjData) -> np.ndarray:
        return np.array(data.xpos[self.cube_bid], dtype=np.float64)

    # ------------------------------------------------------------------ monitor clearance
    def min_monitor_clearance_mm(self, data: mujoco.MjData) -> float:
        rot = data.xmat[self._pt_bid].reshape(-1, 3, 3)
        wpts = np.einsum("nij,nj->ni", rot, self._pt_local) + data.xpos[self._pt_bid]
        diff = wpts - np.clip(wpts, self._mon_min, self._mon_max)
        return float(np.sqrt(np.min(np.einsum("ij,ij->i", diff, diff))) * 1000.0)


class MonitorClearance:
    """Monitor clearance [mm] of a commanded 6-joint configuration (own scratch MjData)."""

    def __init__(self, model: mujoco.MjModel, monitor: Optional[SceneMonitor] = None) -> None:
        self.model = model
        self.monitor = monitor if monitor is not None else SceneMonitor(model)
        self._data = mujoco.MjData(model)
        mujoco.mj_forward(model, self._data)
        self._qadrs = np.array(
            [int(model.jnt_qposadr[int(model.joint(n).id)]) for n in JOINT_NAMES],
            dtype=np.int32,
        )

    def __call__(self, q6) -> float:
        self._data.qpos[self._qadrs] = np.asarray(q6, dtype=np.float64)[:6]
        mujoco.mj_kinematics(self.model, self._data)
        return self.monitor.min_monitor_clearance_mm(self._data)
