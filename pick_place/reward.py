"""Reward function skeleton for Advanced Pick-and-Place.

TODO: 보상 구조(단계별 / Progress 기반 / 희소 등) 확정 후 구현.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def pick_place_reward(
    *,
    before: dict[str, Any],
    after: dict[str, Any],
    action: np.ndarray,
    success: bool,
    failure: bool,
) -> tuple[float, dict[str, float]]:
    """Compute step reward and term breakdown (TBD)."""
    raise NotImplementedError(
        "Reward function is TBD. Implement pick_place_reward in pick_place/reward.py."
    )
