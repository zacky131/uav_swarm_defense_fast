"""Constrained planar unicycle dynamics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import ArenaConfig, DefenderConfig
from uav_swarm_defense.core.angles import wrap_angle
from uav_swarm_defense.envs.state import DefenderState


def update_defenders(
    state: DefenderState,
    actions: NDArray[np.float32],
    config: DefenderConfig,
    arena: ArenaConfig,
    dt: float,
) -> tuple[float, int]:
    """Apply semi-implicit Euler integration and return energy use and boundary hits."""
    energy, boundary_mask = update_defenders_with_boundary_mask(state, actions, config, arena, dt)
    return energy, int(np.count_nonzero(boundary_mask))


def update_defenders_with_boundary_mask(
    state: DefenderState,
    actions: NDArray[np.float32],
    config: DefenderConfig,
    arena: ArenaConfig,
    dt: float,
) -> tuple[float, NDArray[np.bool_]]:
    """Apply dynamics and expose exactly which defenders contacted a boundary."""
    active = state.active_mask & state.alive_mask & (state.energy > 0)
    previous = state.energy.copy()
    acceleration = np.clip(actions[:, 0], -1, 1) * config.max_acceleration
    turn_rate = np.clip(actions[:, 1], -1, 1) * config.max_turn_rate
    state.speeds[active] = np.clip(
        state.speeds[active] + acceleration[active] * dt, config.min_speed, config.max_speed
    )
    state.headings[active] = wrap_angle(state.headings[active] + turn_rate[active] * dt)
    state.velocities[:] = 0.0
    state.velocities[active, 0] = state.speeds[active] * np.cos(state.headings[active])
    state.velocities[active, 1] = state.speeds[active] * np.sin(state.headings[active])
    candidate = state.positions.copy()
    candidate[active] += state.velocities[active] * dt
    clipped = candidate.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], arena.x_min, arena.x_max)
    clipped[:, 1] = np.clip(clipped[:, 1], arena.y_min, arena.y_max)
    boundary_mask = active & np.any(candidate != clipped, axis=1)
    state.positions[active] = clipped[active]
    drain = dt * (
        config.idle_energy_rate
        + config.motion_energy_rate * state.speeds
        + config.acceleration_energy_rate * np.abs(acceleration)
    )
    state.energy[active] = np.maximum(0.0, state.energy[active] - drain[active])
    state.active_mask[state.energy <= 0] = False
    return float(np.sum(previous - state.energy)), boundary_mask
