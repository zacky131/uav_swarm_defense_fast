"""Relation-specific local graph actor encoder."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.graph_learning.reachability_diagnostic import (
    ObservedReachabilityAblation,
    ReachabilityVariant,
)
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.networks.entity_encoders import EntityEncoder
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock


class RelationActorEncoder(nn.Module):
    """Message passing from observed teammates, attackers, and asset to ego."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        feature_spec: GraphFeatureSpec,
        relation: str,
        top_k: int | None,
        embedding_dim: int = 64,
        layers: int = 2,
        activation: str = "tanh",
        orthogonal: bool = True,
        edge_embedding_dim: int = 32,
        reachability_variant: ReachabilityVariant = "observed",
        selection_seed: int = 0,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.feature_spec = feature_spec
        self.relation = relation
        self.top_k = top_k
        self.reachability_variant = reachability_variant
        self.selection_seed = selection_seed
        self.reachability_ablation = (
            ObservedReachabilityAblation(feature_spec, reachability_variant)
            if "reachability" in relation
            else None
        )
        self.output_dim = embedding_dim
        self.ego_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.defender_encoder = EntityEncoder(12, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(6, embedding_dim, activation, orthogonal)
        da_edge_dim = (
            feature_spec.reachability_da_edge_dim
            if "reachability" in relation
            else feature_spec.generic_da_edge_dim
        )
        self.layers = nn.ModuleList(
            [
                RelationUpdateBlock(
                    embedding_dim,
                    feature_spec.dd_edge_dim,
                    da_edge_dim,
                    edge_embedding_dim,
                    activation,
                    orthogonal,
                    shared_relation_map=relation == "relation_distance_shared",
                )
                for _ in range(layers)
            ]
        )

    def forward(self, observations: Tensor) -> Tensor:
        """Encode one local graph with deterministic optional pruning."""
        structured = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        graph_relation = self.relation
        if self.relation == "relation_distance_geometry_only":
            attacker_features = structured.attacker_features.clone()
            # Remove derived threat-time inputs while preserving local geometry,
            # confidence, track age, group, validity, and the common tensor schema.
            attacker_features[..., 7:10] = 0.0
            structured = replace(structured, attacker_features=attacker_features)
            graph_relation = "relation_distance"
        graph = build_local_actor_graph(
            structured,
            self.feature_spec,
            graph_relation,
            self.top_k,
            self.selection_seed,
        )
        if self.reachability_ablation is not None:
            ablated = self.reachability_ablation(structured)
            graph = replace(
                graph,
                da_edge_features=torch.where(
                    graph.da_edge_mask.unsqueeze(-1),
                    ablated,
                    torch.zeros_like(ablated),
                ),
            )
        ego = self.ego_encoder(graph.ego_features)
        defenders = self.defender_encoder(graph.defender_features, graph.defender_mask)
        attackers = self.attacker_encoder(graph.attacker_features, graph.attacker_mask)
        asset = self.asset_encoder(graph.asset_features)
        for layer in self.layers:
            ego = layer(
                ego,
                defenders,
                graph.dd_edge_mask,
                attackers,
                graph.da_edge_mask,
                asset,
                graph.dd_edge_features,
                graph.da_edge_features,
            )
        return ego
