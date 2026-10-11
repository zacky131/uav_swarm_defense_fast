"""Relation-specific local graph actor encoder."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import cast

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
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec, LocalActorGraphBatch
from uav_swarm_defense.networks.entity_encoders import EntityEncoder
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock


@dataclass(frozen=True)
class RelationActorDiagnostics:
    """Final-layer typed messages and the masks that admit them."""

    dd_messages: Tensor
    da_messages: Tensor
    dd_mask: Tensor
    da_mask: Tensor
    dd_distances: Tensor
    da_distances: Tensor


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
        random_dwell_steps: int = 13,
        random_episode_fixed: bool = False,
        episode_steps: int | None = None,
        aggregation: str = "masked_mean",
    ) -> None:
        super().__init__()
        self.aggregation = aggregation
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.feature_spec = feature_spec
        self.relation = relation
        self.top_k = top_k
        self.reachability_variant = reachability_variant
        self.selection_seed = selection_seed
        self.random_dwell_steps = random_dwell_steps
        self.random_episode_fixed = random_episode_fixed
        self.episode_steps = episode_steps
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
                    aggregation=aggregation,
                )
                for _ in range(layers)
            ]
        )

    def _build_graph(
        self, observations: Tensor, top_k_override: int | None = None
    ) -> LocalActorGraphBatch:
        """Build the actor graph, with an optional diagnostic-only nearest budget."""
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
        effective_top_k = self.top_k if top_k_override is None else top_k_override
        if top_k_override is not None and graph_relation == "relation_full":
            # The counterfactual retains the nearest DD and AD relation while
            # preserving the frozen all-valid actor's learned parameters.
            graph_relation = "relation_distance"
        graph = build_local_actor_graph(
            structured,
            self.feature_spec,
            graph_relation,
            effective_top_k,
            self.selection_seed,
            self.episode_steps,
            self.random_dwell_steps,
            self.random_episode_fixed,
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
        return graph

    def _encode(
        self,
        observations: Tensor,
        *,
        collect_diagnostics: bool,
        top_k_override: int | None = None,
    ) -> tuple[Tensor, RelationActorDiagnostics | None]:
        graph = self._build_graph(observations, top_k_override)
        ego = self.ego_encoder(graph.ego_features)
        defenders = self.defender_encoder(graph.defender_features, graph.defender_mask)
        attackers = self.attacker_encoder(graph.attacker_features, graph.attacker_mask)
        asset = self.asset_encoder(graph.asset_features)
        final_dd_messages: Tensor | None = None
        final_da_messages: Tensor | None = None
        for module in self.layers:
            layer = cast(RelationUpdateBlock, module)
            ego, final_dd_messages, final_da_messages = layer.forward_with_messages(
                ego,
                defenders,
                graph.dd_edge_mask,
                attackers,
                graph.da_edge_mask,
                asset,
                graph.dd_edge_features,
                graph.da_edge_features,
            )
        diagnostics = None
        if collect_diagnostics:
            if final_dd_messages is None or final_da_messages is None:
                raise RuntimeError("relation diagnostics require at least one message layer")
            diagnostics = RelationActorDiagnostics(
                dd_messages=final_dd_messages,
                da_messages=final_da_messages,
                dd_mask=graph.dd_edge_mask,
                da_mask=graph.da_edge_mask,
                dd_distances=graph.dd_edge_features[..., 4],
                da_distances=graph.da_edge_features[..., 4],
            )
        return ego, diagnostics

    def forward(self, observations: Tensor) -> Tensor:
        """Encode one local graph with deterministic optional pruning."""
        encoded, _ = self._encode(observations, collect_diagnostics=False)
        return encoded

    def forward_with_diagnostics(
        self,
        observations: Tensor,
        *,
        top_k_override: int | None = None,
    ) -> tuple[Tensor, RelationActorDiagnostics]:
        """Encode observations and expose final-layer messages for evaluation."""
        encoded, diagnostics = self._encode(
            observations,
            collect_diagnostics=True,
            top_k_override=top_k_override,
        )
        if diagnostics is None:  # pragma: no cover - guarded by collect_diagnostics
            raise RuntimeError("relation diagnostics were not collected")
        return encoded, diagnostics
