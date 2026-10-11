"""Bounded deterministic pursuit and lead-interception controllers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import DefenderConfig
from uav_swarm_defense.core.angles import wrap_angle


@dataclass(frozen=True)
class LeadInterceptionController:
    """Finite lead/LOS-rate guidance in the environment's normalized action space."""

    config: DefenderConfig
    turn_gain: float = 1.8
    navigation_gain: float = 2.5
    speed_gain: float = 0.7
    maximum_lookahead_seconds: float = 8.0

    def command(
        self,
        position: NDArray[np.floating],
        heading: float,
        speed: float,
        target_position: NDArray[np.floating],
        target_velocity: NDArray[np.floating],
        defender_velocity: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float32]:
        """Return clipped acceleration and turn-rate commands."""
        relative = np.asarray(target_position, np.float64) - np.asarray(position, np.float64)
        target_velocity64 = np.asarray(target_velocity, np.float64)
        if defender_velocity is None:
            defender_velocity64 = speed * np.asarray([np.cos(heading), np.sin(heading)])
        else:
            defender_velocity64 = np.asarray(defender_velocity, np.float64)
        relative_velocity = target_velocity64 - defender_velocity64
        distance = max(float(np.linalg.norm(relative)), 1e-6)
        closing_speed = max(-float(np.dot(relative, relative_velocity)) / distance, 0.0)
        intercept_time = min(
            distance / max(self.config.max_speed + closing_speed, 1e-6),
            self.maximum_lookahead_seconds,
        )
        aim = relative + target_velocity64 * intercept_time
        desired_heading = float(np.arctan2(aim[1], aim[0]))
        heading_error = float(wrap_angle(desired_heading - heading))
        los_rate = float(np.cross(relative, relative_velocity)) / (distance * distance)
        turn_rate = self.turn_gain * heading_error + self.navigation_gain * los_rate
        desired_speed = np.clip(
            self.speed_gain * distance + closing_speed,
            self.config.min_speed,
            self.config.max_speed,
        )
        acceleration = (desired_speed - speed) / self.config.max_acceleration
        return np.asarray(
            [
                np.clip(acceleration, -1.0, 1.0),
                np.clip(turn_rate / self.config.max_turn_rate, -1.0, 1.0),
            ],
            np.float32,
        )
