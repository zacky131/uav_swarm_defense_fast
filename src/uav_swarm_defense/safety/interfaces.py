"""Common safety-filter state and result contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import ArenaConfig, DefenderConfig


@dataclass(frozen=True)
class SafetyState:
    """The defender state available to a runtime motion-command filter."""

    positions: NDArray[np.float64]
    headings: NDArray[np.float64]
    speeds: NDArray[np.float64]
    active_mask: NDArray[np.bool_]
    defender: DefenderConfig
    arena: ArenaConfig
    dt: float


@dataclass(frozen=True)
class SafetyResult:
    """Projected commands plus transparent intervention diagnostics."""

    commands: NDArray[np.float32]
    activated: NDArray[np.bool_]
    correction_norms: NDArray[np.float64]
    infeasible: bool
    fallback_used: bool
    latency_seconds: float
    status: str


class SafetyFilter(Protocol):
    """Interchangeable stateless safety-filter interface."""

    def filter(
        self,
        commands: NDArray[np.floating],
        state: SafetyState,
    ) -> SafetyResult:
        """Project one joint defender command."""


def predict_one_step(
    commands: NDArray[np.floating],
    state: SafetyState,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Match the environment's semi-implicit defender integration."""
    actions = np.clip(np.asarray(commands, dtype=np.float64), -1.0, 1.0)
    speeds = state.speeds.copy()
    headings = state.headings.copy()
    speeds[state.active_mask] = np.clip(
        speeds[state.active_mask]
        + actions[state.active_mask, 0] * state.defender.max_acceleration * state.dt,
        state.defender.min_speed,
        state.defender.max_speed,
    )
    headings[state.active_mask] += (
        actions[state.active_mask, 1] * state.defender.max_turn_rate * state.dt
    )
    velocities = np.column_stack((speeds * np.cos(headings), speeds * np.sin(headings)))
    positions = state.positions.copy()
    positions[state.active_mask] += velocities[state.active_mask] * state.dt
    return positions, headings, speeds
