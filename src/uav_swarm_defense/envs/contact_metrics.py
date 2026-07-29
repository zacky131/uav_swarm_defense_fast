"""Stateful collision and boundary contact accounting."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class ContactStepCounts:
    """Safety counts contributed by one simulation transition."""

    unique_collision_events: int
    collision_pair_steps: int
    boundary_entry_events: int
    boundary_violation_steps: int


@dataclass
class ContactTracker:
    """Track contact transitions without conflating events and occupied steps."""

    active_collision_pairs: set[tuple[int, int]] = field(default_factory=set)
    active_boundary_defenders: set[int] = field(default_factory=set)

    def reset(self) -> None:
        """Clear all active contacts at an episode boundary."""
        self.active_collision_pairs.clear()
        self.active_boundary_defenders.clear()

    def observe(
        self,
        collision_pairs: NDArray[np.integer],
        boundary_mask: NDArray[np.bool_],
    ) -> ContactStepCounts:
        """Return event starts and per-step occupancy for the current contacts."""
        pairs_array = np.asarray(collision_pairs, dtype=np.int64)
        if pairs_array.size == 0:
            pairs_array = pairs_array.reshape(0, 2)
        if pairs_array.ndim != 2 or pairs_array.shape[1] != 2:
            raise ValueError("collision_pairs must have shape [pairs, 2]")
        current_pairs: set[tuple[int, int]] = set()
        for first, second in pairs_array:
            if first == second:
                raise ValueError("self-collision pairs are invalid")
            current_pairs.add((min(int(first), int(second)), max(int(first), int(second))))
        boundary = np.asarray(boundary_mask, dtype=bool)
        if boundary.ndim != 1:
            raise ValueError("boundary_mask must be one-dimensional")
        current_boundary = {int(index) for index in np.flatnonzero(boundary)}
        result = ContactStepCounts(
            unique_collision_events=len(current_pairs - self.active_collision_pairs),
            collision_pair_steps=len(current_pairs),
            boundary_entry_events=len(current_boundary - self.active_boundary_defenders),
            boundary_violation_steps=len(current_boundary),
        )
        self.active_collision_pairs = current_pairs
        self.active_boundary_defenders = current_boundary
        return result
