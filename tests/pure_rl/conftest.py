"""Shared pytest fixtures for pure_rl tests (run: python -m pytest tests/pure_rl -q)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running integration test (deselect with -m 'not slow')")


@pytest.fixture(scope="session")
def cfg():
    from pure_rl.config import load_config

    return load_config()


@pytest.fixture(scope="session")
def mj_model(cfg):
    import mujoco

    from pure_rl.config import resolve_repo_path

    return mujoco.MjModel.from_xml_path(str(resolve_repo_path(cfg["sim"]["model_xml"])))


@pytest.fixture(scope="session")
def kin(mj_model):
    from pure_rl.kinematics import SO101Kinematics

    return SO101Kinematics.from_model(mj_model)
