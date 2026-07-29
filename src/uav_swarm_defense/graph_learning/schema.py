"""Explicit local-actor and global-critic graph schemas."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from torch import Tensor

from uav_swarm_defense.config.models import EnvironmentConfig


@dataclass(frozen=True)
class StructuredActorBatch:
    """One defender's masked structured observation, batched."""

    ego_features: Tensor
    defender_features: Tensor
    defender_mask: Tensor
    attacker_features: Tensor
    attacker_mask: Tensor
    asset_features: Tensor


@dataclass(frozen=True)
class LocalActorGraphBatch(StructuredActorBatch):
    """Local actor entities plus relation-specific observed edge tensors."""

    dd_edge_features: Tensor
    dd_edge_mask: Tensor
    da_edge_features: Tensor
    da_edge_mask: Tensor


@dataclass(frozen=True)
class GlobalCriticGraphBatch:
    """Centralized graph available only to the training-time critic."""

    defender_features: Tensor
    defender_mask: Tensor
    attacker_features: Tensor
    attacker_mask: Tensor
    asset_features: Tensor
    relation_features: dict[str, Tensor]
    relation_masks: dict[str, Tensor]


@dataclass(frozen=True)
class GraphFeatureSpec:
    """Capacity-independent feature and normalization definition."""

    ego_dim: int = 14
    defender_dim: int = 12
    attacker_dim: int = 14
    asset_dim: int = 6
    dd_edge_dim: int = 8
    generic_da_edge_dim: int = 8
    reachability_da_edge_dim: int = 12
    state_defender_dim: int = 10
    state_attacker_dim: int = 10
    state_asset_dim: int = 8
    x_span: float = 105.0
    y_span: float = 80.0
    defense_line_x: float = 0.0
    arena_x_min: float = -5.0
    defender_max_speed: float = 8.0
    attacker_max_speed: float = 5.5
    capture_radius: float = 1.5
    max_time: float = 120.0

    @classmethod
    def from_environment(cls, config: EnvironmentConfig) -> GraphFeatureSpec:
        """Build actor-safe normalization constants from public configuration."""
        return cls(
            x_span=config.arena.x_max - config.arena.x_min,
            y_span=config.arena.y_max - config.arena.y_min,
            defense_line_x=config.arena.defense_line_x,
            arena_x_min=config.arena.x_min,
            defender_max_speed=config.defenders.max_speed,
            attacker_max_speed=config.attackers.max_speed,
            capture_radius=config.defenders.capture_radius,
            max_time=config.graph.max_time,
        )

    def to_dict(self) -> dict[str, int | float]:
        """Return a checkpoint-safe normalization schema."""
        return asdict(self)
