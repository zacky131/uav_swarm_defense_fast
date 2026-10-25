"""Construct flat, set, relation, attention, and reachability actors."""

from __future__ import annotations

from torch import nn

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.networks.actor import SharedActor
from uav_swarm_defense.networks.attention_actor import AttentionActorEncoder
from uav_swarm_defense.networks.casec_sparse_relation_actor import (
    CASECSparseRelationActorEncoder,
)
from uav_swarm_defense.networks.deepsets_actor import DeepSetsActorEncoder
from uav_swarm_defense.networks.encoded_actor import EncodedActor
from uav_swarm_defense.networks.filtered_mlp_actor import FilteredMLPActorEncoder
from uav_swarm_defense.networks.magat_relation_actor import MAGATRelationActorEncoder
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder


def build_actor(
    observation_dim: int,
    action_dim: int,
    config: TrainingConfig,
    environment: EnvironmentConfig | None,
) -> nn.Module:
    """Build the configured actor while preserving the frozen flat implementation."""
    if config.actor_encoder == "flat":
        return SharedActor(
            observation_dim,
            action_dim,
            config.hidden_sizes,
            config.activation,
            config.orthogonal_initialization,
            config.actor_output_gain,
            config.log_std_min,
            config.log_std_max,
        )
    if environment is None:
        raise ValueError("structured actor encoders require an environment configuration")
    common = (
        environment.defenders.max_count,
        environment.attackers.max_count,
        config.graph_embedding_dim,
        config.activation,
        config.orthogonal_initialization,
    )
    if config.actor_encoder == "filtered_mlp_k1":
        if config.graph_top_k != 1:
            raise ValueError("filtered_mlp_k1 requires DD=AD=1")
        encoder = FilteredMLPActorEncoder(
            environment.defenders.max_count, environment.attackers.max_count,
            GraphFeatureSpec.from_environment(environment), config.graph_embedding_dim,
            config.hidden_sizes, config.activation, config.orthogonal_initialization,
        )
        output_dim = config.graph_embedding_dim
    elif config.actor_encoder == "deepsets":
        encoder: nn.Module = DeepSetsActorEncoder(*common)
        output_dim = config.graph_embedding_dim * 4
    elif config.actor_encoder == "attention":
        encoder = AttentionActorEncoder(
            environment.defenders.max_count,
            environment.attackers.max_count,
            config.graph_embedding_dim,
            config.graph_attention_heads,
            config.activation,
            config.orthogonal_initialization,
        )
        output_dim = config.graph_embedding_dim
    elif config.actor_encoder == "magat_relation_attention":
        encoder = MAGATRelationActorEncoder(
            environment.defenders.max_count,
            environment.attackers.max_count,
            GraphFeatureSpec.from_environment(environment),
            config.graph_embedding_dim,
            config.graph_message_layers,
            config.graph_attention_heads,
            config.activation,
            config.orthogonal_initialization,
            config.graph_edge_embedding_dim,
        )
        output_dim = config.graph_embedding_dim
    elif config.actor_encoder == "casec_sparse_relation":
        encoder = CASECSparseRelationActorEncoder(
            environment.defenders.max_count,
            environment.attackers.max_count,
            GraphFeatureSpec.from_environment(environment),
            config.graph_top_k,
            action_dim,
            config.graph_embedding_dim,
            config.graph_message_layers,
            config.activation,
            config.orthogonal_initialization,
            config.graph_edge_embedding_dim,
        )
        output_dim = config.graph_embedding_dim
    else:
        top_k = (
            config.graph_top_k
            if config.actor_encoder
            in {
                "relation_distance",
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
            }
            else None
        )
        encoder = RelationActorEncoder(
            environment.defenders.max_count,
            environment.attackers.max_count,
            GraphFeatureSpec.from_environment(environment),
            config.actor_encoder,
            top_k,
            config.graph_embedding_dim,
            config.graph_message_layers,
            config.activation,
            config.orthogonal_initialization,
            config.graph_edge_embedding_dim,
            config.reachability_variant,
            config.seed,
            config.random_relation_dwell_steps,
            config.random_relation_mode == "episode_fixed",
            environment.simulation.max_steps,
            config.graph_aggregation,
        )
        output_dim = config.graph_embedding_dim
    return EncodedActor(
        encoder,
        output_dim,
        action_dim,
        config.actor_head_hidden_sizes,
        config.activation,
        config.orthogonal_initialization,
        config.actor_output_gain,
        config.log_std_min,
        config.log_std_max,
    )
