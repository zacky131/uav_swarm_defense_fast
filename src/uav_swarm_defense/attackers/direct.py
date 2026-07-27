"""Direct-to-line attacker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.attackers.base import headings_to_points
from uav_swarm_defense.core.types import WorldView


@dataclass
class DirectStrategy:
    """Steer toward each attacker's assigned penetration point."""

    def desired_headings(self, world: WorldView, indexes: NDArray[np.int64]) -> NDArray[np.float32]:
        """Aim at the nearest point of the protected line."""
        targets = np.column_stack(
            (
                np.full(indexes.size, world.defense_line_x, np.float32),
                np.clip(world.attacker_positions[indexes, 1], world.y_min, world.y_max),
            )
        ).astype(np.float32)
        return headings_to_points(world.attacker_positions[indexes], targets)
