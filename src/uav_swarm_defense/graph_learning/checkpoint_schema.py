"""Capacity-invariant Stage 3 graph checkpoint metadata."""

from __future__ import annotations

from typing import Any

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import TrainingConfig


def uses_graph_schema(config: TrainingConfig) -> bool:
    """Return whether actor or critic uses the Stage 3 structured schema."""
    return config.actor_encoder != "flat" or config.critic_encoder == "graph_team_value"


def graph_checkpoint_schema(
    config: TrainingConfig,
    environment: EnvironmentConfig,
) -> dict[str, Any]:
    """Describe learned feature semantics without embedding entity capacities."""
    spec = GraphFeatureSpec.from_environment(environment)
    return {
        "actor_model_type": config.actor_encoder,
        "critic_model_type": config.critic_encoder
        or {
            "agent_conditioned": "m1_agent_conditioned",
            "team_value": "m2_team_value",
        }.get(config.critic_variant, config.critic_variant),
        "node_feature_dimensions": {
            "ego": spec.ego_dim,
            "defender_local": spec.defender_dim,
            "attacker_local": spec.attacker_dim,
            "asset_local": spec.asset_dim,
            "defender_global": spec.state_defender_dim,
            "attacker_global": spec.state_attacker_dim,
            "asset_global": spec.state_asset_dim,
        },
        "edge_feature_dimensions": {
            "defender_defender": spec.dd_edge_dim,
            "defender_attacker_generic": spec.generic_da_edge_dim,
            "defender_attacker_reachability": spec.reachability_da_edge_dim,
        },
        "relation_names": [
            "teammate_to_ego",
            "attacker_to_ego",
            "asset_to_ego",
            "global_defender_attacker",
        ],
        "embedding_dimension": config.graph_embedding_dim,
        "edge_embedding_dimension": config.graph_edge_embedding_dim,
        "message_passing_layers": config.graph_message_layers,
        "aggregation": config.graph_aggregation,
        "attention_heads": config.graph_attention_heads,
        "action_dimension": 2,
        "normalization_definitions": {
            "positions": "arena-span normalized",
            "velocities": "vehicle-max-speed normalized",
            "times": "clipped to graph.max_time and divided by graph.max_time",
            "reference_values": spec.to_dict(),
        },
        "graph_pruning_type": config.actor_encoder,
        "top_k": config.graph_top_k
        if config.actor_encoder
        in {
            "relation_distance",
            "filtered_mlp_k1",
            "relation_prior_matched",
            "relation_prior_urgency",
            "relation_prior_intercept",
            "relation_prior_doctrine",
            "relation_distance_random",
            "relation_distance_sticky_random",
            "relation_distance_shared",
            "relation_distance_geometry_only",
            "relation_reachability_topk",
            "relation_distance_reachability",
            "casec_sparse_relation",
        }
        else None,
        "random_relation_mode": config.random_relation_mode
        if config.actor_encoder == "relation_distance_sticky_random"
        else None,
        "random_relation_dwell_steps": config.random_relation_dwell_steps
        if config.actor_encoder == "relation_distance_sticky_random"
        else None,
        "reachability_variant": config.reachability_variant
        if "reachability" in config.actor_encoder
        else None,
        "oracle_reachability_features": config.oracle_reachability_features,
    }


def validate_graph_feature_schema(
    expected: dict[str, Any],
    actual: dict[str, Any],
) -> None:
    """Require learned feature semantics while allowing different capacities."""
    keys = (
        "actor_model_type",
        "critic_model_type",
        "node_feature_dimensions",
        "edge_feature_dimensions",
        "relation_names",
        "embedding_dimension",
        "edge_embedding_dimension",
        "message_passing_layers",
        "aggregation",
        "attention_heads",
        "action_dimension",
        "graph_pruning_type",
        "top_k",
    )
    mismatched = [key for key in keys if expected.get(key) != actual.get(key)]
    for key in ("reachability_variant", "oracle_reachability_features"):
        if key in expected and expected.get(key) != actual.get(key):
            mismatched.append(key)
    expected_normalization = dict(expected.get("normalization_definitions", {}))
    actual_normalization = dict(actual.get("normalization_definitions", {}))
    expected_normalization.pop("reference_values", None)
    actual_normalization.pop("reference_values", None)
    if expected_normalization != actual_normalization:
        mismatched.append("normalization_definitions")
    if mismatched:
        raise ValueError(f"graph checkpoint feature schema mismatch: {mismatched}")
