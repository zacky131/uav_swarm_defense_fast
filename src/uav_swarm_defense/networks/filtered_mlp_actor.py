"""Non-graph control with exactly the canonical nearest-k1 admitted records."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.networks.mlp import build_mlp


class FilteredMLPActorEncoder(nn.Module):
    """Concatenate one selected record per type; no message passing or pooling network."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        feature_spec: GraphFeatureSpec,
        embedding_dim: int,
        hidden_sizes: list[int],
        activation: str,
        orthogonal: bool,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.feature_spec = feature_spec
        # ego 14 + context 6 + DD entity 12 + AD entity 14 + edges 8+8 + presence 2
        self.network = build_mlp(64, hidden_sizes, embedding_dim, activation, 1.0, orthogonal)

    def selected_input(self, observations: Tensor) -> Tensor:
        batch = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        graph = build_local_actor_graph(batch, self.feature_spec, "relation_distance", 1)

        def select(values: Tensor, mask: Tensor) -> Tensor:
            # At most one nonzero record; sum removes padded slot identity.
            return torch.where(mask.unsqueeze(-1), values, torch.zeros_like(values)).sum(dim=1)

        return torch.cat(
            (
                graph.ego_features,
                graph.asset_features,
                select(graph.defender_features, graph.dd_edge_mask),
                select(graph.attacker_features, graph.da_edge_mask),
                select(graph.dd_edge_features, graph.dd_edge_mask),
                select(graph.da_edge_features, graph.da_edge_mask),
                graph.dd_edge_mask.any(-1, keepdim=True).to(observations.dtype),
                graph.da_edge_mask.any(-1, keepdim=True).to(observations.dtype),
            ),
            dim=-1,
        )

    def forward(self, observations: Tensor) -> Tensor:
        return self.network(self.selected_input(observations))
