"""Feasibility check: can the task be solved through the 10 Hz action interface at all?

A hand-written waypoint follower (test-only, uses ground-truth cube pose, never used for
training and never imported by the package) drives the env through the same `step(a)`
interface the policy uses. If it succeeds, the shield / judge / reward chain is consistent:
success is physically reachable, the judge detects it, and the potential climbs to 6.0.

Run directly for a verbose trace:  python tests/pure_rl/test_oracle_feasibility.py 100 101
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pure_rl.env import PickPlace10HzEnv  # noqa: E402
from pure_rl.kinematics import CUBE_HALF, SURFACE_Z, TARGET_XY, yaw_mod_90  # noqa: E402

PICK_PITCH = np.radians(75.0)
PLACE_PITCH = np.radians(50.5)


class WaypointOracle:
    """Proportional task-space follower: a = clip(error / action_scale)."""

    def __init__(self, env: PickPlace10HzEnv) -> None:
        self.env = env
        self.scale = np.asarray(env.cfg["action"]["scale"], dtype=np.float64)
        self.wps: list[tuple[str, np.ndarray, float, float, float, int]] = []
        self.idx = 0
        self.hold = 0

    def plan(self) -> None:
        env, kin = self.env, self.env.kin
        cube = env.mon.cube_pos(env.data)
        yaw = yaw_mod_90(env.mon.cube_yaw(env.data))
        q0 = float(-np.arctan2(cube[1] - kin.p_pan[1], cube[0] - kin.p_pan[0]))
        q4p = kin.roll_for_closing_yaw(q0, PICK_PITCH, yaw)
        c = kin.closing_axis_world(q0, PICK_PITCH, q4p)
        a_pick = kin.approach_axis_world(q0, PICK_PITCH)
        grasp = cube - 0.020 * c
        grasp[2] = max(grasp[2], SURFACE_Z + 0.011)
        pre = grasp - 0.055 * a_pick
        pre[2] = max(pre[2], SURFACE_Z + 0.065)

        q0t = float(-np.arctan2(TARGET_XY[1] - kin.p_pan[1], TARGET_XY[0] - kin.p_pan[0]))
        q4t = kin.roll_for_closing_yaw(q0t, PLACE_PITCH, 0.0)
        ct = kin.closing_axis_world(q0t, PLACE_PITCH, q4t)
        a_place = kin.approach_axis_world(q0t, PLACE_PITCH)
        tilt = abs(PICK_PITCH - PLACE_PITCH)
        half_vert = CUBE_HALF * (np.cos(tilt) + np.sin(tilt))
        high = np.array([0.384, 0.0, SURFACE_Z + CUBE_HALF + 0.055]) - 0.013 * ct
        place = np.array([0.384, 0.0, SURFACE_Z + half_vert + 0.009]) - 0.013 * ct
        retreat = place - 0.060 * a_place + np.array([0.0, 0.0, 0.030])
        ready = np.array([0.23, 0.0, 0.14])

        # name, tcp, pitch, q4, grip, hold_steps
        self.wps = [
            ("pre_grasp", pre, PICK_PITCH, q4p, 0.50, 0),
            ("descend", grasp, PICK_PITCH, q4p, 0.50, 1),
            ("close", grasp, PICK_PITCH, q4p, 0.05, 3),
            ("lift", grasp + np.array([0, 0, 0.062]), PICK_PITCH, q4p, 0.05, 1),
            ("transport", high, PLACE_PITCH, q4t, 0.05, 0),
            ("lower", place, PLACE_PITCH, q4t, 0.05, 1),
            ("open", place, PLACE_PITCH, q4t, 0.30, 1),
            ("retreat", retreat, PLACE_PITCH, q4t, 0.35, 0),
            ("ready", ready, np.radians(55.0), 0.0, 0.50, 10_000),
        ]
        self.idx = 0
        self.hold = 0

    def act(self) -> np.ndarray:
        tcp_c, pitch_c, q4_c, grip_c = self.env.shield.decompose(self.env.q_cmd)
        name, tcp, pitch, q4, grip, hold = self.wps[self.idx]
        err = np.concatenate([tcp - tcp_c, [pitch - pitch_c, q4 - q4_c, grip - grip_c]])
        tol_xyz = 0.005 if name in ("pre_grasp", "transport", "retreat") else 0.003
        reached = (
            np.linalg.norm(err[:3]) <= tol_xyz
            and abs(err[3]) <= np.radians(1.5)
            and abs(err[4]) <= 0.03
            and abs(err[5]) <= 0.02
        )
        if reached:
            self.hold += 1
            if self.hold > hold and self.idx < len(self.wps) - 1:
                self.idx += 1
                self.hold = 0
        return np.clip(err / self.scale, -0.85, 0.85)


def run_oracle(env: PickPlace10HzEnv, seed: int, verbose: bool = False) -> dict:
    env.reset(seed=seed)
    oracle = WaypointOracle(env)
    oracle.plan()
    phis, ret, info = [], 0.0, {}
    for t in range(env.max_steps):
        _, r, te, tr, info = env.step(oracle.act())
        ret += r
        phis.append(info["phi"])
        if verbose and (t % 5 == 0 or te or tr):
            print(f"t={env.data.time:5.1f}s wp={oracle.wps[oracle.idx][0]:9s} stage={info['stage']} "
                  f"phi={info['phi']:.2f} hold={info['hold_steps']:2d} r={r:+.3f} "
                  f"lift={env.mon.cube_bottom_above_surface(env.data)*1e3:5.1f}mm margin={info['margin_mm']:+.1f}")
        if te or tr:
            break
    st = info["episode_stats"]
    return {"stats": st, "phis": phis, "return": ret, "final_terms": info["reward_terms"]}


@pytest.mark.slow
def test_task_is_solvable_through_action_interface(cfg):
    env = PickPlace10HzEnv(cfg)
    results = [run_oracle(env, s) for s in (100, 103, 106, 109, 112, 115)]
    succ = [r for r in results if r["stats"]["is_success"]]
    assert len(succ) >= 5, [r["stats"]["termination_reason"] for r in results]
    for r in succ:
        assert abs(r["phis"][-1] - 6.0) < 1e-6           # potential reaches its cap
        assert r["final_terms"]["success"] == 15.0
        assert r["stats"]["elapsed_s"] < 30.0
        assert not r["stats"]["any_collision"]
        assert r["stats"]["is_success_rule"]


if __name__ == "__main__":
    e = PickPlace10HzEnv()
    seeds = [int(s) for s in sys.argv[1:]] or [100]
    for s in seeds:
        out = run_oracle(e, s, verbose=True)
        st = out["stats"]
        print(f"seed {s}: success={st['is_success']} rule={st['is_success_rule']} reason={st['termination_reason']} "
              f"t={st['elapsed_s']:.1f}s margin={st['margin_mm']:+.2f} return={out['return']:.2f} "
              f"terms={ {k: round(v, 2) for k, v in st['reward_terms_sum'].items() if v} }")
