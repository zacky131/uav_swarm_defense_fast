"""Angular operations using the convention ``[-pi, pi)``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def wrap_angle(angle: float | NDArray[np.floating]) -> float | NDArray[np.floating]:
    """Wrap radians consistently into the half-open interval ``[-pi, pi)``."""
    wrapped = (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if np.ndim(angle) == 0 else wrapped


def relative_bearing(
    source: NDArray[np.floating], target: NDArray[np.floating], heading: float
) -> float:
    """Return wrapped bearing from a headed source point to a target point."""
    delta = np.asarray(target) - np.asarray(source)
    return float(wrap_angle(np.arctan2(delta[1], delta[0]) - heading))
