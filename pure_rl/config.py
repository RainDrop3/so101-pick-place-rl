"""Config loading helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import yaml

from . import ENV_VERSION, OBS_VERSION, REWARD_VERSION

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


def load_config(path: Optional[str | Path] = None) -> dict[str, Any]:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    versions = cfg.get("versions", {})
    expected = {"env": ENV_VERSION, "obs": OBS_VERSION, "reward": REWARD_VERSION}
    for key, value in expected.items():
        if versions.get(key) != value:
            raise ValueError(f"config versions.{key}={versions.get(key)!r} != code {value!r}")
    if abs(float(cfg["reward"]["gamma"]) - float(cfg["training"]["gamma"])) > 1e-12:
        raise ValueError("reward.gamma must equal training.gamma (potential-based shaping)")
    return cfg


def copy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(cfg)


def config_hash(cfg: dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def seed_range(pair: list[int]) -> list[int]:
    lo, hi = int(pair[0]), int(pair[1])
    return list(range(lo, hi + 1))
