"""Proportional kinematic target guidance."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import DefenderConfig
from uav_swarm_defense.core.angles import wrap_angle


@dataclass
class KinematicGuidanceController:
    """Saturated heading and speed guidance compatible with a future MPC interface."""

    config: DefenderConfig
    turn_gain: float = 2.0
    speed_gain: float = 0.5
    lookahead: float = 0.5

    def command(
        self,
        position: NDArray[np.floating],
        heading: float,
        speed: float,
        target_position: NDArray[np.floating],
        target_velocity: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float32]:
        """Return finite normalized acceleration and angular-rate commands."""
        target = np.asarray(target_position, dtype=np.float32).copy()
        if target_velocity is not None:
            target += np.asarray(target_velocity, dtype=np.float32) * self.lookahead
        delta = target - np.asarray(position)
        distance = float(np.linalg.norm(delta))
        desired_heading = float(np.arctan2(delta[1], delta[0]))
        heading_error = float(wrap_angle(desired_heading - heading))
        turn_rate = np.clip(self.turn_gain * heading_error / self.config.max_turn_rate, -1.0, 1.0)
        desired_speed = np.clip(
            self.speed_gain * distance, self.config.min_speed, self.config.max_speed
        )
        acceleration = np.clip((desired_speed - speed) / self.config.max_acceleration, -1.0, 1.0)
        return np.asarray([acceleration, turn_rate], np.float32)
