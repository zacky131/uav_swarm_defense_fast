"""Attacker strategy registry."""

from __future__ import annotations

from uav_swarm_defense.attackers.apollonius_approx import ApolloniusApproxStrategy
from uav_swarm_defense.attackers.base import AttackerStrategy
from uav_swarm_defense.attackers.coordinated_split import CoordinatedSplitStrategy
from uav_swarm_defense.attackers.direct import DirectStrategy
from uav_swarm_defense.attackers.reactive import ReactiveStrategy
from uav_swarm_defense.config.models import AttackerConfig


def create_attacker_strategy(name: str, config: AttackerConfig) -> AttackerStrategy:
    """Construct a built-in strategy or raise a clear configuration error."""
    strategies: dict[str, AttackerStrategy] = {
        "direct": DirectStrategy(),
        "reactive": ReactiveStrategy(config.reactive_repulsion, config.reactive_range),
        "apollonius_approx": ApolloniusApproxStrategy(config.candidate_points),
        "coordinated_split": CoordinatedSplitStrategy(config.group_offsets),
    }
    try:
        return strategies[name]
    except KeyError as error:
        raise ValueError(
            f"unknown attacker strategy {name!r}; choose one of {sorted(strategies)}"
        ) from error
