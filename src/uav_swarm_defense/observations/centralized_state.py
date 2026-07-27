"""Noise-free centralized state for CTDE critics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.normalization import affine_to_unit, clip_unit
from uav_swarm_defense.envs.state import EpisodeState


def build_centralized_state(state: EpisodeState, config: EnvironmentConfig) -> NDArray[np.float32]:
    """Return a deterministic flat global state without sensing noise."""
    defenders, attackers, arena = state.defenders, state.attackers, config.arena
    d = np.zeros((config.defenders.max_count, 10), np.float32)
    d[:, 0] = affine_to_unit(defenders.positions[:, 0], arena.x_min, arena.x_max)
    d[:, 1] = affine_to_unit(defenders.positions[:, 1], arena.y_min, arena.y_max)
    d[:, 2:4] = clip_unit(defenders.velocities / config.defenders.max_speed)
    d[:, 4] = np.sin(defenders.headings)
    d[:, 5] = np.cos(defenders.headings)
    d[:, 6] = defenders.speeds / config.defenders.max_speed
    d[:, 7] = defenders.energy / config.defenders.initial_energy
    d[:, 8] = defenders.active_mask
    d[:, 9] = defenders.alive_mask
    a = np.zeros((config.attackers.max_count, 10), np.float32)
    a[:, 0] = affine_to_unit(attackers.positions[:, 0], arena.x_min, arena.x_max)
    a[:, 1] = affine_to_unit(attackers.positions[:, 1], arena.y_min, arena.y_max)
    a[:, 2:4] = clip_unit(attackers.velocities / config.attackers.max_speed)
    a[:, 4] = np.sin(attackers.headings)
    a[:, 5] = np.cos(attackers.headings)
    a[:, 6] = attackers.speeds / config.attackers.max_speed
    a[:, 7] = attackers.active_mask
    a[:, 8] = attackers.intercepted_mask
    a[:, 9] = attackers.penetrated_mask
    global_features = np.asarray(
        [
            affine_to_unit(arena.defense_line_x, arena.x_min, arena.x_max),
            state.current_step / config.simulation.max_steps,
            state.next_spawn_index / config.attackers.episode_total,
            state.total_interceptions / config.attackers.episode_total,
            state.total_penetrations / config.attackers.episode_total,
            np.mean(defenders.active_mask),
            np.mean(attackers.active_mask),
            1.0,
        ],
        dtype=np.float32,
    )
    return clip_unit(np.concatenate((d.ravel(), a.ravel(), global_features)))
