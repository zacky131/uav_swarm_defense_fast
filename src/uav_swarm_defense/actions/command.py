"""Physical action command value object."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionCommand:
    """Normalized longitudinal acceleration and angular-rate command."""

    acceleration: float
    turn_rate: float
