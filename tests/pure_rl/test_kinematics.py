"""Closed-form FK / IK of pure_rl.kinematics vs MuJoCo."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from pure_rl.kinematics import JOINT_NAMES


@pytest.fixture(scope="module")
def mj_fk(mj_model):
    data = mujoco.MjData(mj_model)
    adr = np.array([mj_model.jnt_qposadr[mj_model.joint(n).id] for n in JOINT_NAMES])
    jid = {n: int(mj_model.joint(n).id) for n in JOINT_NAMES}
    sid = int(mj_model.site("gripperframe").id)

    def run(q):
        data.qpos[adr] = q
        mujoco.mj_kinematics(mj_model, data)
        return data

    return run, jid, sid


def test_fk_tcp_matches_mujoco(kin, mj_fk):
    run, _, sid = mj_fk
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(300):
        q = rng.uniform(kin.ranges[:, 0], kin.ranges[:, 1])
        d = run(q)
        worst = max(worst, float(np.max(np.abs(kin.fk_tcp(q) - d.site_xpos[sid]))))
    assert worst < 1e-9, worst


def _wrist_z(kin, q):
    al1 = q[1] + kin.a1_0
    al2 = q[1] + q[2] + kin.a2_0
    return kin.z_sh - kin.L1 * np.sin(al1) - kin.L2 * np.sin(al2)


def _tcp_radial(kin, q):
    """Radial TCP distance in the arm plane (negative = reaching behind the pan axis)."""
    al1 = q[1] + kin.a1_0
    al2 = q[1] + q[2] + kin.a2_0
    r_w = kin.r_sh + kin.L1 * np.cos(al1) + kin.L2 * np.cos(al2)
    dx, _, dz = kin.tcp_offset_in_wrist(q[4])
    p = q[1] + q[2] + q[3]
    return r_w + dx * np.cos(p) + dz * np.sin(p)


def test_solve_nearest_recovers_q(kin):
    rng = np.random.default_rng(2)
    solved = 0
    n = 400
    for _ in range(n):
        q = rng.uniform(kin.ranges[:, 0], kin.ranges[:, 1])
        q[1:4] *= 0.6  # mostly forward-reaching configurations
        tcp = kin.fk_tcp(q)
        sol = kin.solve_nearest(tcp, kin.pitch_of(q), q[4], q_ref=q, min_wrist_z=0.022)
        if _wrist_z(kin, q) < 0.022:
            assert sol is None
            continue
        if _tcp_radial(kin, q) <= 1e-3:
            # reaching behind the pan axis: IK returns the mirrored (front) q0 branch instead
            continue
        assert sol is not None
        solved += 1
        assert np.max(np.abs(sol - q[:5])) < 1e-7
        assert np.allclose(kin.fk_tcp(np.r_[sol, 0.0]), tcp, atol=1e-9)
    assert solved > 0.7 * n


def test_solve_all_branches_consistent(kin):
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(300):
        tcp = np.array([rng.uniform(0.15, 0.40), rng.uniform(-0.14, 0.14), rng.uniform(0.01, 0.18)])
        pitch = np.radians(rng.uniform(30.0, 82.0))
        q4 = rng.uniform(-1.8, 1.8)
        for q5 in kin.solve_all(tcp, pitch, q4):
            hits += 1
            assert np.allclose(kin.fk_tcp(q5), tcp, atol=1e-9)
            assert abs(kin.pitch_of(q5) - pitch) < 1e-9
            near = kin.solve_nearest(tcp, pitch, q4, q_ref=q5)
            assert np.max(np.abs(near - q5)) < 1e-12
    assert hits > 100


def test_ready_pose(kin, cfg):
    q = kin.ready_pose()
    assert q.shape == (6,)
    assert np.allclose(kin.fk_tcp(q), [0.23, 0.0, 0.14], atol=1e-9)
    assert abs(np.degrees(kin.pitch_of(q)) - 55.0) < 1e-9
    assert abs(q[4]) < 1e-12 and abs(q[5] - 0.50) < 1e-12
    assert np.all(q >= kin.ranges[:, 0]) and np.all(q <= kin.ranges[:, 1])


def test_ee_yaw_matches_closing_axis(kin, mj_fk):
    run, jid, _ = mj_fk
    rng = np.random.default_rng(4)
    for _ in range(200):
        q = rng.uniform(kin.ranges[:, 0], kin.ranges[:, 1])
        c = kin.closing_axis_world(q[0], kin.pitch_of(q), q[4])
        assert abs(np.linalg.norm(c) - 1.0) < 1e-12
        yaw = kin.ee_yaw(q)
        assert abs(np.arctan2(np.sin(yaw - np.arctan2(c[1], c[0])), np.cos(yaw - np.arctan2(c[1], c[0])))) < 1e-12
        # closing axis vs MuJoCo jaw geometry (same construction as from_model)
        d = run(q)
        c_mj = np.cross(d.xaxis[jid["gripper"]], -d.xaxis[jid["wrist_roll"]])
        c_mj /= np.linalg.norm(c_mj)
        assert np.linalg.norm(c - c_mj) < 1e-9
