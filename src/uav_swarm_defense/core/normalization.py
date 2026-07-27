"""Stable feature normalization helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def affine_to_unit(
    value: NDArray[np.floating] | float, low: float, high: float
) -> NDArray[np.float32]:
    """Map values from ``[low, high]`` to ``[-1, 1]`` with clipping."""
    result = 2.0 * (np.asarray(value, dtype=np.float32) - low) / max(high - low, 1e-8) - 1.0
    return np.clip(result, -1.0, 1.0).astype(np.float32)


def clip_unit(value: NDArray[np.floating] | float) -> NDArray[np.float32]:
    """Return finite float32 values clipped to ``[-1, 1]``."""
    return np.clip(np.nan_to_num(value), -1.0, 1.0).astype(np.float32)
