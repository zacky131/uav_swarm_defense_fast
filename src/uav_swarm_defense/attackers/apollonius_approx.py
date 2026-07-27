"""Fast candidate-point strategy inspired by time-to-arrival geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.types import WorldView


@dataclass
class ApolloniusApproxStrategy:
    """Choose a line point with approximate attacker arrival advantage."""

    candidate_count: int = 21

    def desired_headings(self, world: WorldView, indexes: NDArray[np.int64]) -> NDArray[np.float32]:
        """Score line candidates; this is explicitly not a globally optimal solution."""
        y = np.linspace(world.y_min, world.y_max, self.candidate_count, dtype=np.float32)
        points = np.column_stack((np.full_like(y, world.defense_line_x), y))
        pos = world.attacker_positions[indexes]
        attacker_time = np.linalg.norm(pos[:, None, :] - points[None, :, :], axis=-1) / 4.5
        defenders = world.defender_positions[world.defender_active]
        if defenders.size:
            defender_time = np.min(
                np.linalg.norm(defenders[:, None, :] - points[None, :, :], axis=-1) / 8.0,
                axis=0,
            )
        else:
            defender_time = np.full(y.size, 120.0)
        group_separation = np.abs(y[None, :] - world.attacker_groups[indexes, None] * 5.0)
        score = defender_time[None, :] - attacker_time + 0.01 * group_separation
        targets = points[np.argmax(score, axis=1)]
        delta = targets - pos
        return np.arctan2(delta[:, 1], delta[:, 0]).astype(np.float32)
