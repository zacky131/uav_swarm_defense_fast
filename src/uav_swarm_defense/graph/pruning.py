"""Deterministic defender-attacker edge pruning."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def prune_per_source(
    sources: NDArray[np.int64],
    targets: NDArray[np.int64],
    scores: NDArray[np.floating],
    top_k: int,
    largest: bool,
) -> NDArray[np.bool_]:
    """Retain stable top-k targets per source with target-index tie breaking."""
    keep = np.zeros(sources.size, bool)
    for source in np.unique(sources):
        indexes = np.flatnonzero(sources == source)
        primary = -scores[indexes] if largest else scores[indexes]
        order = np.lexsort((targets[indexes], primary))
        keep[indexes[order[:top_k]]] = True
    return keep
