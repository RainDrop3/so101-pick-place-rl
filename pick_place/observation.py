"""Observation builder skeleton for Advanced Pick-and-Place.

TODO: 관측 공간 구성(관절, 카메라 픽셀, 상대 좌표, 상태 플래그 등) 확정 후 구현.
"""

from __future__ import annotations

from typing import Any

from gymnasium import spaces
import numpy as np


IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480


class PickPlaceObservationBuilder:
    """Skeleton observation builder (TBD)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        # TODO: 관측 차원 확정 후 spaces.Box shape 수정
        self.space: spaces.Space | None = None

    def reset(self) -> None:
        """Reset episode-local observation buffers (e.g., previous pixels)."""

    def build(self, state: dict[str, Any]) -> np.ndarray:
        """Build policy observation vector from environment state."""
        raise NotImplementedError(
            "Observation space is TBD. Define features in pick_place/observation.py."
        )
