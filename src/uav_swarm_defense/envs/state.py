"""Preallocated structure-of-arrays simulation state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class DefenderState:
    """Contiguous defender arrays used by the physics loop."""

    positions: NDArray[np.float32]
    velocities: NDArray[np.float32]
    headings: NDArray[np.float32]
    speeds: NDArray[np.float32]
    energy: NDArray[np.float32]
    active_mask: NDArray[np.bool_]
    alive_mask: NDArray[np.bool_]
    assigned_target: NDArray[np.int32]
    role: NDArray[np.int32]
    activation_timer: NDArray[np.int32]

    @classmethod
    def allocate(cls, count: int) -> DefenderState:
        """Allocate a zero-filled state with stable capacity."""
        return cls(
            np.zeros((count, 2), np.float32),
            np.zeros((count, 2), np.float32),
            np.zeros(count, np.float32),
            np.zeros(count, np.float32),
            np.zeros(count, np.float32),
            np.zeros(count, bool),
            np.ones(count, bool),
            np.full(count, -1, np.int32),
            np.zeros(count, np.int32),
            np.zeros(count, np.int32),
        )


@dataclass
class AttackerState:
    """Contiguous attacker arrays and event masks."""

    positions: NDArray[np.float32]
    velocities: NDArray[np.float32]
    headings: NDArray[np.float32]
    speeds: NDArray[np.float32]
    spawned_mask: NDArray[np.bool_]
    active_mask: NDArray[np.bool_]
    intercepted_mask: NDArray[np.bool_]
    penetrated_mask: NDArray[np.bool_]
    strategy_id: NDArray[np.int32]
    spawn_time: NDArray[np.float32]
    group_id: NDArray[np.int32]
    penetration_y: NDArray[np.float32]

    @classmethod
    def allocate(cls, count: int) -> AttackerState:
        """Allocate an empty stable-slot attacker state."""
        return cls(
            np.zeros((count, 2), np.float32),
            np.zeros((count, 2), np.float32),
            np.zeros(count, np.float32),
            np.zeros(count, np.float32),
            np.zeros(count, bool),
            np.zeros(count, bool),
            np.zeros(count, bool),
            np.zeros(count, bool),
            np.zeros(count, np.int32),
            np.full(count, np.inf, np.float32),
            np.zeros(count, np.int32),
            np.zeros(count, np.float32),
        )


@dataclass
class EpisodeState:
    """Scalar episode state and preallocated entity arrays."""

    defenders: DefenderState
    attackers: AttackerState
    current_step: int = 0
    simulation_time: float = 0.0
    next_spawn_index: int = 0
    total_interceptions: int = 0
    total_penetrations: int = 0
    cumulative_energy: float = 0.0
    cumulative_active_defender_time: float = 0.0
    terminated: bool = False
    truncated: bool = False
