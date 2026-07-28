"""Parameter-shared Stage 2 neural networks."""

from uav_swarm_defense.networks.actor import SharedActor
from uav_swarm_defense.networks.centralized_critic import CentralizedCritic
from uav_swarm_defense.networks.local_critic import LocalCritic
from uav_swarm_defense.networks.mappo_critics import (
    EntityPooledCritic,
    NormalizedCentralizedCritic,
    TeamValueCritic,
)

__all__ = [
    "CentralizedCritic",
    "EntityPooledCritic",
    "LocalCritic",
    "NormalizedCentralizedCritic",
    "SharedActor",
    "TeamValueCritic",
]
