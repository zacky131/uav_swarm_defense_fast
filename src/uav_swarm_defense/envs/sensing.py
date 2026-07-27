"""Vectorized finite-range, finite-FOV stochastic sensing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import SensorConfig
from uav_swarm_defense.core.angles import wrap_angle
from uav_swarm_defense.envs.state import EpisodeState

LineOfSightHook = Callable[[NDArray[np.float32], NDArray[np.float32]], NDArray[np.bool_]]


@dataclass
class SensingResult:
    """Sensing masks, noisy relative states, confidence, and track ages."""

    visibility: NDArray[np.bool_]
    relative_position: NDArray[np.float32]
    relative_velocity: NDArray[np.float32]
    confidence: NDArray[np.float32]
    age: NDArray[np.float32]


def sense(
    state: EpisodeState,
    config: SensorConfig,
    rng: np.random.Generator,
    previous_age: NDArray[np.float32],
    line_of_sight: LineOfSightHook | None = None,
) -> SensingResult:
    """Sense active attackers using only the provided seeded generator."""
    defenders, attackers = state.defenders, state.attackers
    relative = attackers.positions[None, :, :] - defenders.positions[:, None, :]
    relative_velocity = attackers.velocities[None, :, :] - defenders.velocities[:, None, :]
    distance = np.linalg.norm(relative, axis=-1)
    bearing = wrap_angle(
        np.arctan2(relative[:, :, 1], relative[:, :, 0]) - defenders.headings[:, None]
    )
    visibility = (
        defenders.active_mask[:, None]
        & attackers.active_mask[None, :]
        & (distance <= config.range)
        & (np.abs(bearing) <= config.field_of_view / 2.0)
    )
    if line_of_sight is not None:
        visibility &= line_of_sight(defenders.positions, attackers.positions)
    if config.missed_detection_probability > 0:
        visibility &= rng.random(visibility.shape) >= config.missed_detection_probability
    noisy_position = relative + rng.normal(
        0.0, config.position_noise_std, size=relative.shape
    ).astype(np.float32)
    noisy_velocity = relative_velocity + rng.normal(
        0.0, config.velocity_noise_std, size=relative_velocity.shape
    ).astype(np.float32)
    confidence = np.clip(1.0 - distance / config.range, 0.0, 1.0).astype(np.float32)
    confidence *= visibility
    age = np.where(visibility, 0.0, np.minimum(previous_age + 1, config.max_track_age)).astype(
        np.float32
    )
    return SensingResult(visibility, noisy_position, noisy_velocity, confidence, age)
