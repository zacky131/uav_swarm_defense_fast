"""Controller protocol for future MPC replacement."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class GuidanceController(Protocol):
    """Map current kinematics and a target track to normalized motion."""

    def command(
        self,
        position: NDArray[np.floating],
        heading: float,
        speed: float,
        target_position: NDArray[np.floating],
        target_velocity: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float32]:
        """Return ``[normalized acceleration, normalized turn rate]``."""
        ...
