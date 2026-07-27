"""Independent finite reward components."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from uav_swarm_defense.config.models import EnvironmentConfig


@dataclass(frozen=True)
class RewardComponents:
    """Signed additive components of one team reward."""

    intercept_reward: float
    penetration_penalty: float
    time_penalty: float
    active_defender_cost: float
    energy_cost: float
    collision_penalty: float
    boundary_penalty: float
    invalid_action_penalty: float
    progress_reward: float = 0.0

    @property
    def total(self) -> float:
        """Return the exact sum of component values."""
        return float(sum(asdict(self).values()))

    def to_dict(self) -> dict[str, float]:
        """Return JSON-safe named reward diagnostics, including total."""
        values = asdict(self)
        values["total"] = self.total
        return values


def compute_team_reward(
    config: EnvironmentConfig,
    interceptions: int,
    penetrations: int,
    active_defenders: int,
    energy_used: float,
    collisions: int,
    boundary_violations: int,
    invalid_actions: int,
) -> RewardComponents:
    """Compute all signed reward terms independently."""
    weights = config.reward
    return RewardComponents(
        weights.intercept * interceptions,
        -weights.penetration * penetrations,
        -weights.time,
        -weights.active_defender * active_defenders * config.simulation.dt,
        -weights.energy * energy_used,
        -weights.collision * collisions,
        -weights.boundary * boundary_violations,
        -weights.invalid_action * invalid_actions,
    )
