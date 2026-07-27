"""Controller output value object."""

from dataclasses import dataclass


@dataclass(frozen=True)
class GuidanceCommand:
    """Normalized controller output."""

    acceleration: float
    turn_rate: float
