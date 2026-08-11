"""Deterministic finite emergency command."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.core.angles import wrap_angle
from uav_swarm_defense.safety.interfaces import SafetyState


def emergency_brake_toward_center(state: SafetyState) -> NDArray[np.float32]:
    """Brake and turn toward the arena center without using attacker truth."""
    center = np.asarray(
        [
            0.5 * (state.arena.x_min + state.arena.x_max),
            0.5 * (state.arena.y_min + state.arena.y_max),
        ],
        dtype=np.float64,
    )
    delta = center[None, :] - state.positions
    desired = np.arctan2(delta[:, 1], delta[:, 0])
    turn = wrap_angle(desired - state.headings) / max(
        state.defender.max_turn_rate * state.dt,
        1e-9,
    )
    command = np.column_stack((-np.ones(state.positions.shape[0]), np.clip(turn, -1.0, 1.0)))
    command[~state.active_mask] = 0.0
    return command.astype(np.float32)
