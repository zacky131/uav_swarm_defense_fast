"""Reactive line-seeking strategy with smooth defender avoidance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.types import WorldView


@dataclass
class ReactiveStrategy:
    """Combine line attraction with inverse-distance defender repulsion."""

    repulsion: float = 2.0
    avoidance_range: float = 15.0

    def desired_headings(self, world: WorldView, indexes: NDArray[np.int64]) -> NDArray[np.float32]:
        """Compute numerically stable desired headings."""
        pos = world.attacker_positions[indexes]
        attraction = np.column_stack(
            (np.full(indexes.size, -1.0, np.float32), np.zeros(indexes.size, np.float32))
        )
        defenders = world.defender_positions[world.defender_active]
        if defenders.size:
            delta = pos[:, None, :] - defenders[None, :, :]
            dist = np.linalg.norm(delta, axis=-1)
            weight = np.where(
                dist < self.avoidance_range,
                (1.0 - dist / self.avoidance_range) / np.maximum(dist, 1e-4),
                0.0,
            )
            repulsive = np.sum(delta * weight[:, :, None], axis=1)
            desired = attraction + self.repulsion * repulsive
        else:
            desired = attraction
        return np.arctan2(desired[:, 1], desired[:, 0]).astype(np.float32)
