"""Pure target-allocation metrics shared by training and evaluation."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def invalid_assignment_count(
    targets: NDArray[np.integer],
    target_masks: NDArray[np.bool_],
    active_defenders: NDArray[np.bool_],
) -> int:
    """Count active target selections rejected by their actor-safe masks."""
    values = np.asarray(targets, np.int64)
    masks = np.asarray(target_masks, bool)
    active = np.asarray(active_defenders, bool)
    rows = np.arange(values.size)
    in_range = (values >= 0) & (values < masks.shape[1])
    valid = in_range & masks[rows, values.clip(0, masks.shape[1] - 1)]
    return int(np.count_nonzero(active & ~valid))


def duplicate_assignment_count(
    targets: NDArray[np.integer],
    active_defenders: NDArray[np.bool_],
    no_target_index: int,
) -> int:
    """Count redundant active defenders beyond the first per real target."""
    values = np.asarray(targets, np.int64)
    selected = values[np.asarray(active_defenders, bool) & (values != no_target_index)]
    if not selected.size:
        return 0
    counts = np.bincount(selected, minlength=no_target_index)
    return int(np.maximum(counts - 1, 0).sum())


def urgent_unassigned_count(
    targets: NDArray[np.integer],
    urgent_attackers: NDArray[np.bool_],
    active_defenders: NDArray[np.bool_],
    no_target_index: int,
) -> int:
    """Count urgent targets with no active assigned defender."""
    values = np.asarray(targets, np.int64)
    assigned = values[np.asarray(active_defenders, bool) & (values != no_target_index)]
    covered = np.zeros(np.asarray(urgent_attackers).size, bool)
    covered[assigned[(assigned >= 0) & (assigned < covered.size)]] = True
    return int(np.count_nonzero(np.asarray(urgent_attackers, bool) & ~covered))
