"""Vectorized capture, penetration, collision, and boundary events."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.geometry import collision_pairs, pairwise_distances
from uav_swarm_defense.envs.state import EpisodeState


def process_events(
    state: EpisodeState,
    capture_radius: float,
    collision_radius: float,
    defense_line_x: float,
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    """Resolve captures before penetrations, guaranteeing mutually exclusive outcomes."""
    defenders = state.defenders
    attackers = state.attackers
    active_d = defenders.active_mask & defenders.alive_mask
    active_a = attackers.active_mask.copy()
    distances = pairwise_distances(defenders.positions, attackers.positions)
    capture_matrix = (distances <= capture_radius) & active_d[:, None] & active_a[None, :]
    captured = np.flatnonzero(np.any(capture_matrix, axis=0)).astype(np.int64)
    if captured.size:
        attackers.active_mask[captured] = False
        attackers.intercepted_mask[captured] = True
    penetrated = np.flatnonzero(
        attackers.active_mask & (attackers.positions[:, 0] <= defense_line_x)
    ).astype(np.int64)
    if penetrated.size:
        attackers.active_mask[penetrated] = False
        attackers.penetrated_mask[penetrated] = True
    collisions = len(collision_pairs(defenders.positions, active_d, collision_radius))
    state.total_interceptions += int(captured.size)
    state.total_penetrations += int(penetrated.size)
    return captured, penetrated, collisions
