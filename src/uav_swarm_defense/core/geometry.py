"""Vectorized planar geometry."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def pairwise_displacements(
    first: NDArray[np.floating], second: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Return displacements ``second[j] - first[i]`` for all pairs."""
    return (second[None, :, :] - first[:, None, :]).astype(np.float32)


def pairwise_distances(
    first: NDArray[np.floating], second: NDArray[np.floating]
) -> NDArray[np.float32]:
    """Return Euclidean distances for all points in two arrays."""
    return np.linalg.norm(pairwise_displacements(first, second), axis=-1).astype(np.float32)


def collision_pairs(
    positions: NDArray[np.floating], active: NDArray[np.bool_], radius: float
) -> NDArray[np.int64]:
    """Return unique active index pairs closer than twice the body radius."""
    distances = pairwise_distances(positions, positions)
    valid = active[:, None] & active[None, :]
    mask = np.triu(valid & (distances < 2.0 * radius), k=1)
    return np.argwhere(mask).astype(np.int64)
