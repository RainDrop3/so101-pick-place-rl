"""Safety shield (design spec §3.2 steps 1-6)."""

from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from pure_rl.kinematics import SURFACE_Z
from pure_rl.shield import SafetyShield, ShieldResult


@pytest.fixture(scope="module")
def clearance_fn(mj_model):
    try:
        from pure_rl.scene import MonitorClearance
    except ImportError:
        return lambda q: 999.0
    return MonitorClearance(mj_model)


@pytest.fixture(scope="module")
def shield(kin, cfg, clearance_fn):
    return SafetyShield(kin, cfg["shield"], cfg["action"]["scale"], dt=0.10, clearance_fn=clearance_fn)


def _random_reachable_q(kin, sh, rng):
    """Random command inside the shield boxes with a valid IK solution."""
    while True:
        tcp = np.array([
            rng.uniform(sh.box_lo[0], sh.box_hi[0]),
            rng.uniform(sh.box_lo[1], sh.box_hi[1]),
            rng.uniform(sh.box_lo[2], sh.box_hi[2]),
        ])
        pitch = rng.uniform(sh.box_lo[3], sh.box_hi[3])
        q4 = rng.uniform(sh.box_lo[4], sh.box_hi[4])
        grip = rng.uniform(sh.box_lo[5], sh.box_hi[5])
        q5 = kin.solve(tcp, pitch, q4, min_wrist_z=sh.min_wrist_z)
        if q5 is not None:
            return np.r_[q5, grip]


def _meas_near(kin, q_cmd, rng, max_err_m=0.050):
    """q_meas whose FK is within ~max_err_m of FK(q_cmd)."""
    tcp_c = kin.fk_tcp(q_cmd)
    for _ in range(100):
        q = q_cmd + rng.normal(0.0, 0.04, 6)
        q = np.clip(q, kin.ranges[:, 0], kin.ranges[:, 1])
        if np.linalg.norm(kin.fk_tcp(q) - tcp_c) <= max_err_m:
            return q
    return q_cmd.copy()


def test_decompose_roundtrip(kin, shield):
    q = kin.ready_pose()
    tcp, pitch, q4, grip = shield.decompose(q)
    assert np.allclose(tcp, [0.23, 0.0, 0.14], atol=1e-9)
    assert abs(np.degrees(pitch) - 55.0) < 1e-9
    assert q4 == q[4] and grip == q[5]


def test_zero_action_invariance(kin, shield):
    rng = np.random.default_rng(10)
    big_err = 0
    for i in range(500):
        q_cmd = kin.ready_pose() if i == 0 else _random_reachable_q(kin, shield, rng)
        q_meas = q_cmd.copy() if i % 2 == 0 else _meas_near(kin, q_cmd, rng)
        if np.linalg.norm(kin.fk_tcp(q_meas) - kin.fk_tcp(q_cmd)) > shield.lead_m:
            big_err += 1
        r = shield.step(np.zeros(6), q_cmd, q_meas)
        assert isinstance(r, ShieldResult)
        assert np.max(np.abs(r.q_next - q_cmd)) < 1e-9
        assert not r.ik_projected and not r.lead_clipped and r.vel_scale == 1.0
    assert big_err > 0  # the > 30 mm tracking-error case was exercised


def test_zero_action_after_random_rollout(kin, shield):
    """q_cmd produced by the shield itself (joint interpolation) is a fixed point for a = 0."""
    rng = np.random.default_rng(11)
    q = kin.ready_pose()
    for _ in range(300):
        q = shield.step(rng.uniform(-1, 1, 6), q, q).q_next
        r0 = shield.step(np.zeros(6), q, q)
        assert np.max(np.abs(r0.q_next - q)) < 1e-9


def test_random_actions_safe(kin, shield):
    rng = np.random.default_rng(12)
    q_cmd = kin.ready_pose()
    q_meas = q_cmd.copy()
    lo_xyz, hi_xyz = shield.box_lo[:3], shield.box_hi[:3]
    worst_box = 0.0
    worst_lead_excess = 0.0
    n_proj = 0
    for i in range(2000):
        a = rng.uniform(-1.3, 1.3, 6)
        r = shield.step(a, q_cmd, q_meas)
        qn = r.q_next
        assert qn.shape == (6,) and np.all(np.isfinite(qn))
        assert np.all(qn >= kin.ranges[:, 0]) and np.all(qn <= kin.ranges[:, 1])
        assert np.all(np.abs(qn - q_cmd) <= shield.max_vel * shield.dt + 1e-12)
        assert 0.0 < r.vel_scale <= 1.0
        assert shield.box_lo[3] - 1e-9 <= kin.pitch_of(qn) <= shield.box_hi[3] + 1e-9
        assert shield.box_lo[4] - 1e-9 <= qn[4] <= shield.box_hi[4] + 1e-9
        assert shield.box_lo[5] - 1e-9 <= qn[5] <= shield.box_hi[5] + 1e-9
        tcp = kin.fk_tcp(qn)
        worst_box = max(worst_box, float(np.max(lo_xyz - tcp)), float(np.max(tcp - hi_xyz)))

        tcp_meas = kin.fk_tcp(q_meas)
        radius = max(shield.lead_m, float(np.linalg.norm(kin.fk_tcp(q_cmd) - tcp_meas)))
        excess = float(np.linalg.norm(tcp - tcp_meas)) - radius
        if r.vel_scale == 1.0 and not r.monitor_clamped:
            assert excess <= 1e-9  # exact when no joint-space interpolation happened
        worst_lead_excess = max(worst_lead_excess, excess)
        n_proj += r.ik_projected

        q_cmd = qn
        # alternate perfect tracking and a lagging measurement
        q_meas = q_cmd.copy() if i % 3 else 0.5 * (q_meas + q_cmd)
    # joint-space interpolation (vel / monitor scaling) may bend the path slightly
    assert worst_box < 0.005, worst_box
    assert worst_lead_excess < 0.005, worst_lead_excess
    print(f"\nworst xyz box violation {worst_box * 1e3:.2f} mm, worst lead excess "
          f"{worst_lead_excess * 1e3:.2f} mm, ik_projected {n_proj}/2000")


def test_unreachable_projects(kin, shield):
    # far reach at steep pitch: x = 0.44 is not reachable at 82 deg
    q_cmd = np.r_[kin.solve(np.array([0.33, 0.0, SURFACE_Z + 0.03]), np.radians(80.0), 0.0), 0.3]
    q_meas = q_cmd.copy()
    any_proj = False
    for _ in range(20):
        r = shield.step(np.array([1.0, 0.0, -1.0, 1.0, 0.0, 0.0]), q_cmd, q_meas)
        assert np.all(np.isfinite(r.q_next))
        any_proj |= r.ik_projected
        q_cmd = q_meas = r.q_next
    assert any_proj
    # direct check: IK at the requested pose is impossible
    assert kin.solve_nearest(np.array([0.44, 0.0, SURFACE_Z + 0.03]), np.radians(82.0), 0.0, q_cmd) is None


def test_monitor_clamp_branch(kin, cfg):
    q_cmd = kin.ready_pose()
    calls = []

    def low_except_hold(q):
        calls.append(np.array(q))
        return 0.0 if np.max(np.abs(np.asarray(q) - q_cmd)) > 0 else 50.0

    sh = SafetyShield(kin, cfg["shield"], cfg["action"]["scale"], clearance_fn=low_except_hold)
    r = sh.step(np.array([1.0, 0.5, -1.0, 0.5, 1.0, 1.0]), q_cmd, q_cmd)
    assert r.monitor_clamped and r.shield_hard
    assert np.array_equal(r.q_next, q_cmd)
    assert len(calls) == 1 + 2  # q_vel, m=0.5, m=0.25 (m=0 accepted without a check)

    # half-scale accepted when it is clear enough
    sh2 =SafetyShield(kin, cfg["shield"], cfg["action"]["scale"])
    q_full = sh2.step(np.array([1.0, 0.5, -1.0, 0.5, 1.0, 1.0]), q_cmd, q_cmd).q_next
    thresh = 0.6 * float(np.max(np.abs(q_full - q_cmd)))
    sh3 = SafetyShield(
        kin, cfg["shield"], cfg["action"]["scale"],
        clearance_fn=lambda q: 0.0 if np.max(np.abs(np.asarray(q) - q_cmd)) > thresh else 50.0,
    )
    r3 = sh3.step(np.array([1.0, 0.5, -1.0, 0.5, 1.0, 1.0]), q_cmd, q_cmd)
    assert r3.monitor_clamped
    assert np.allclose(r3.q_next, q_cmd + 0.5 * (q_full - q_cmd), atol=1e-12)


def test_step_timing(kin, shield):
    rng = np.random.default_rng(13)
    q = kin.ready_pose()
    ts = []
    for _ in range(1000):
        a = rng.uniform(-1, 1, 6)
        t0 = time.perf_counter()
        q = shield.step(a, q, q).q_next
        ts.append(time.perf_counter() - t0)
    mean_us = 1e6 * float(np.mean(ts))
    print(f"\nshield.step mean {mean_us:.0f} us, p99 {1e6 * np.percentile(ts, 99):.0f} us (with monitor)")
    if mean_us > 2000:
        warnings.warn(f"shield.step is slow: {mean_us:.0f} us")
