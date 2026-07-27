"""Shared typed aliases and immutable world views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class WorldView:
    """Read-only-by-contract arrays passed to scripted attacker strategies."""

    defender_positions: NDArray[np.float32]
    defender_active: NDArray[np.bool_]
    attacker_positions: NDArray[np.float32]
    attacker_velocities: NDArray[np.float32]
    attacker_headings: NDArray[np.float32]
    attacker_groups: NDArray[np.int32]
    defense_line_x: float
    y_min: float
    y_max: float
