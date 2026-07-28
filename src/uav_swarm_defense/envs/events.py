"""Vectorized capture, penetration, collision, and boundary events."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.geometry import collision_pairs, pairwise_distances
from uav_swarm_defense.envs.state import EpisodeState


@dataclass(frozen=True)
class EventResult:
    """Deterministically attributed events from one simulation transition."""

    captured_attacker_indices: NDArray[np.int64]
    capturing_defender_indices: NDArray[np.int64]
    penetrated_attacker_indices: NDArray[np.int64]
    collision_pairs: NDArray[np.int64]
    capture_supporters: tuple[NDArray[np.int64], ...]
    coalition_supporters: tuple[NDArray[np.int64], ...]

    @property
    def collision_count(self) -> int:
        """Return the number of unique defender collision pairs."""
        return int(self.collision_pairs.shape[0])

    def __iter__(self) -> Iterator[NDArray[np.int64] | int]:
        """Yield the deprecated Stage 1 tuple for backward-compatible unpacking."""
        yield self.captured_attacker_indices
        yield self.penetrated_attacker_indices
        yield self.collision_count


def process_events(
    state: EpisodeState,
    capture_radius: float,
    collision_radius: float,
    defense_line_x: float,
    capture_support_radius: float | None = None,
) -> EventResult:
    """Resolve and attribute events without double counting.

    The capturing defender is the closest active defender, with the smallest
    stable defender index breaking equal-distance ties. Capture supporters are
    all active defenders within ``capture_support_radius`` at the event time.
    """
    defenders = state.defenders
    attackers = state.attackers
    support_radius = capture_radius if capture_support_radius is None else capture_support_radius
    active_d = defenders.active_mask & defenders.alive_mask
    active_a = attackers.active_mask.copy()
    distances = pairwise_distances(defenders.positions, attackers.positions)
    capture_matrix = (distances <= capture_radius) & active_d[:, None] & active_a[None, :]
    captured = np.flatnonzero(np.any(capture_matrix, axis=0)).astype(np.int64)
    capturers = np.empty(captured.size, dtype=np.int64)
    supporters: list[NDArray[np.int64]] = []
    coalition_supporters: list[NDArray[np.int64]] = []
    for event_index, attacker_index in enumerate(captured):
        candidates = np.flatnonzero(capture_matrix[:, attacker_index])
        order = np.lexsort((candidates, distances[candidates, attacker_index]))
        capturers[event_index] = candidates[order[0]]
        supporters.append(candidates.astype(np.int64))
        coalition_supporters.append(
            np.flatnonzero(active_d & (distances[:, attacker_index] <= support_radius)).astype(
                np.int64
            )
        )
    if captured.size:
        attackers.active_mask[captured] = False
        attackers.intercepted_mask[captured] = True
    penetrated = np.flatnonzero(
        attackers.active_mask & (attackers.positions[:, 0] <= defense_line_x)
    ).astype(np.int64)
    if penetrated.size:
        attackers.active_mask[penetrated] = False
        attackers.penetrated_mask[penetrated] = True
    collisions = collision_pairs(defenders.positions, active_d, collision_radius)
    state.total_interceptions += int(captured.size)
    state.total_penetrations += int(penetrated.size)
    return EventResult(
        captured,
        capturers,
        penetrated,
        collisions,
        tuple(supporters),
        tuple(coalition_supporters),
    )
