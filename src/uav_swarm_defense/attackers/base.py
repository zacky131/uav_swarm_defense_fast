"""Attacker strategy interface."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.types import WorldView


class AttackerStrategy(Protocol):
    """Protocol implemented by all scripted attacker behaviors."""

    def desired_headings(self, world: WorldView, indexes: NDArray[np.int64]) -> NDArray[np.float32]:
        """Return desired absolute headings for stable attacker indexes."""
        ...


def headings_to_points(
    positions: NDArray[np.float32], points: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Return headings from positions toward corresponding points."""
    delta = points - positions
    return np.arctan2(delta[:, 1], delta[:, 0]).astype(np.float32)
