"""CASEC-inspired learned sparse-relation actor encoder."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.pruning import deterministic_topk_mask
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec, LocalActorGraphBatch
from uav_swarm_defense.networks.entity_encoders import EntityEncoder
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock
from uav_swarm_defense.networks.mlp import build_mlp
from uav_swarm_defense.networks.pairwise_action_proxy import (
    PairwiseActionProxy,
    topk_importance_mask,
)


class CASECSparseRelationActorEncoder(nn.Module):
    """Distance-backbone actor with learned action-probe variance pruning."""

    pair_dim = 8

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        feature_spec: GraphFeatureSpec,
        top_k: int,
        action_dim: int,
        embedding_dim: int,
        layers: int,
        activation: str,
        orthogonal: bool,
        edge_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.feature_spec = feature_spec
        self.top_k = top_k
        self.output_dim = embedding_dim
        self.ego_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.defender_encoder = EntityEncoder(12, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(6, embedding_dim, activation, orthogonal)
        self.dd_pair_encoder = build_mlp(
            embedding_dim * 2 + 8, [self.pair_dim], self.pair_dim, activation, 1.0, orthogonal
        )
        self.da_pair_encoder = build_mlp(
            embedding_dim * 2 + 8, [self.pair_dim], self.pair_dim, activation, 1.0, orthogonal
        )
        self.asset_pair_encoder = build_mlp(
            embedding_dim * 2, [self.pair_dim], self.pair_dim, activation, 1.0, orthogonal
        )
        self.pairwise_proxy = PairwiseActionProxy(self.pair_dim, action_dim, activation, orthogonal)
        self.ego_utility = build_mlp(
            embedding_dim + action_dim,
            [self.pair_dim],
            1,
            activation,
            1.0,
            orthogonal,
        )
        self.layers = nn.ModuleList(
            RelationUpdateBlock(embedding_dim, 8, 8, edge_embedding_dim, activation, orthogonal)
            for _ in range(layers)
        )
        self.last_zeta: Tensor | None = None
        self.last_selected_mask: Tensor | None = None
        self.last_distance_mask: Tensor | None = None
        self.last_relation_types: Tensor | None = None

    def _represent(
        self, observations: Tensor
    ) -> tuple[
        LocalActorGraphBatch,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
        Tensor,
    ]:
        structured = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        graph = build_local_actor_graph(structured, self.feature_spec, "relation_full")
        ego = self.ego_encoder(graph.ego_features)
        defenders = self.defender_encoder(graph.defender_features, graph.defender_mask)
        attackers = self.attacker_encoder(graph.attacker_features, graph.attacker_mask)
        asset = self.asset_encoder(graph.asset_features)
        dd_ego = ego[:, None, :].expand_as(defenders)
        da_ego = ego[:, None, :].expand_as(attackers)
        dd_pairs = self.dd_pair_encoder(torch.cat((dd_ego, defenders, graph.dd_edge_features), -1))
        da_pairs = self.da_pair_encoder(torch.cat((da_ego, attackers, graph.da_edge_features), -1))
        asset_pair = self.asset_pair_encoder(torch.cat((ego, asset), -1))
        return graph, ego, defenders, attackers, asset, dd_pairs, da_pairs, asset_pair

    def forward(self, observations: Tensor) -> Tensor:
        graph, ego, defenders, attackers, asset, dd_pairs, da_pairs, _asset_pair = self._represent(
            observations
        )
        dd_zeta = self.pairwise_proxy.importance(dd_pairs)
        da_zeta = self.pairwise_proxy.importance(da_pairs)
        dd_selected = topk_importance_mask(dd_zeta, graph.dd_edge_mask, self.top_k)
        da_selected = topk_importance_mask(da_zeta, graph.da_edge_mask, self.top_k)
        selected_graph = replace(graph, dd_edge_mask=dd_selected, da_edge_mask=da_selected)
        for layer in self.layers:
            ego = layer(
                ego,
                defenders,
                selected_graph.dd_edge_mask,
                attackers,
                selected_graph.da_edge_mask,
                asset,
                selected_graph.dd_edge_features,
                selected_graph.da_edge_features,
            )
        asset_mask = torch.ones(ego.shape[0], 1, dtype=torch.bool, device=ego.device)
        self.last_zeta = torch.cat(
            (dd_zeta, da_zeta, torch.zeros_like(asset_mask, dtype=dd_zeta.dtype)), -1
        ).detach()
        self.last_selected_mask = torch.cat((dd_selected, da_selected, asset_mask), -1).detach()
        dd_distance = deterministic_topk_mask(
            -graph.defender_features[..., 4], graph.dd_edge_mask, self.top_k
        )
        da_distance = deterministic_topk_mask(
            -graph.attacker_features[..., 4], graph.da_edge_mask, self.top_k
        )
        self.last_distance_mask = torch.cat((dd_distance, da_distance, asset_mask), -1).detach()
        self.last_relation_types = torch.cat(
            (
                torch.zeros(defenders.shape[1], dtype=torch.long, device=ego.device),
                torch.ones(attackers.shape[1], dtype=torch.long, device=ego.device),
                torch.full((1,), 2, dtype=torch.long, device=ego.device),
            )
        )
        return ego

    def auxiliary_loss(self, observations: Tensor, actions: Tensor, targets: Tensor) -> Tensor:
        """Fit decomposed action utility to stopped-gradient normalized advantages."""
        graph, ego, _defenders, _attackers, _asset, dd_pairs, da_pairs, asset_pair = (
            self._represent(observations)
        )
        action_slots = actions[:, None, :]
        dd_values = self.pairwise_proxy(dd_pairs, action_slots)
        da_values = self.pairwise_proxy(da_pairs, action_slots)
        asset_value = self.pairwise_proxy(asset_pair, actions)
        dd_sum = (dd_values * graph.dd_edge_mask).sum(-1) / graph.dd_edge_mask.sum(-1).clamp_min(1)
        da_sum = (da_values * graph.da_edge_mask).sum(-1) / graph.da_edge_mask.sum(-1).clamp_min(1)
        estimate = (
            self.ego_utility(torch.cat((ego, actions), -1)).squeeze(-1)
            + dd_sum
            + da_sum
            + asset_value
        )
        return torch.mean((estimate - targets.detach()) ** 2)

    def diagnostics(self) -> dict[str, float]:
        if self.last_zeta is None or self.last_selected_mask is None:
            return {}
        selected = self.last_selected_mask
        assert self.last_distance_mask is not None
        union = selected | self.last_distance_mask
        overlap = (selected & self.last_distance_mask).sum(-1).float() / union.sum(-1).clamp_min(1)
        result = {
            "casec_zeta_mean": float(self.last_zeta.mean()),
            "casec_zeta_standard_deviation": float(self.last_zeta.std(unbiased=False)),
            "casec_selected_relation_count": float(selected.sum(-1).float().mean()),
            "casec_distance_selection_overlap": float(overlap.mean()),
        }
        assert self.last_relation_types is not None
        for index, name in enumerate(("teammate", "attacker", "asset")):
            result[f"casec_selected_{name}_count"] = float(
                selected[:, self.last_relation_types == index].sum(-1).float().mean()
            )
        return result
