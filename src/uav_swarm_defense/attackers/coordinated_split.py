"""Coordinated scripted group-sector attacker."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.types import WorldView


@dataclass
class CoordinatedSplitStrategy:
    """Send groups toward separated left, center, and right line sectors."""

    offsets: list[float] = field(default_factory=lambda: [-20.0, 0.0, 20.0])

    def desired_headings(self, world: WorldView, indexes: NDArray[np.int64]) -> NDArray[np.float32]:
        """Map group IDs deterministically to configured penetration sectors."""
        groups = world.attacker_groups[indexes]
        offset = np.asarray(self.offsets, np.float32)[groups % len(self.offsets)]
        targets = np.column_stack((np.full(indexes.size, world.defense_line_x, np.float32), offset))
        delta = targets - world.attacker_positions[indexes]
        return np.arctan2(delta[:, 1], delta[:, 0]).astype(np.float32)
