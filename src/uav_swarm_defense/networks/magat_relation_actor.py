"""MAGAT-inspired soft relation-attention actor encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.networks.entity_encoders import EntityEncoder
from uav_swarm_defense.networks.mlp import build_mlp
from uav_swarm_defense.networks.relation_attention import TypedRelationAttention


class MAGATRelationLayer(nn.Module):
    """Typed relation encoders followed by ego-query multi-head attention."""

    def __init__(
        self,
        embedding_dim: int,
        edge_embedding_dim: int,
        heads: int,
        activation: str,
        orthogonal: bool,
    ) -> None:
        super().__init__()
        pair_hidden = edge_embedding_dim
        self.dd_relation = build_mlp(
            embedding_dim * 2 + 8,
            [pair_hidden],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.da_relation = build_mlp(
            embedding_dim * 2 + 8,
            [pair_hidden],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.asset_relation = build_mlp(
            embedding_dim * 2,
            [pair_hidden],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.type_embeddings = nn.Parameter(torch.zeros(3, embedding_dim))
        self.attention = TypedRelationAttention(embedding_dim, heads)
        self.gate = nn.Linear(embedding_dim, embedding_dim)
        self.fusion = build_mlp(
            embedding_dim * 2,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.normalization = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        ego: Tensor,
        defenders: Tensor,
        defender_mask: Tensor,
        attackers: Tensor,
        attacker_mask: Tensor,
        asset: Tensor,
        dd_edges: Tensor,
        da_edges: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Update ego and return attention weights, mask, and relation types."""
        dd = self.dd_relation(
            torch.cat((ego[:, None, :].expand_as(defenders), defenders, dd_edges), -1)
        )
        da = self.da_relation(
            torch.cat((ego[:, None, :].expand_as(attackers), attackers, da_edges), -1)
        )
        asset_relation = self.asset_relation(torch.cat((ego, asset), -1))[:, None, :]
        dd = dd + self.type_embeddings[0]
        da = da + self.type_embeddings[1]
        asset_relation = asset_relation + self.type_embeddings[2]
        relations = torch.cat((dd, da, asset_relation), dim=1)
        asset_mask = torch.ones(ego.shape[0], 1, dtype=torch.bool, device=ego.device)
        mask = torch.cat((defender_mask, attacker_mask, asset_mask), dim=1)
        relations = torch.where(mask[..., None], relations, torch.zeros_like(relations))
        message, weights = self.attention(ego, relations, mask)
        gate = torch.sigmoid(self.gate(ego))
        update = self.fusion(torch.cat((ego, gate * message), dim=-1))
        relation_types = torch.cat(
            (
                torch.zeros(defenders.shape[1], dtype=torch.long, device=ego.device),
                torch.ones(attackers.shape[1], dtype=torch.long, device=ego.device),
                torch.full((1,), 2, dtype=torch.long, device=ego.device),
            )
        )
        return self.normalization(ego + update), weights, mask, relation_types


class MAGATRelationActorEncoder(nn.Module):
    """Capacity-invariant continuous-control actor inspired by MAGAT."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        feature_spec: GraphFeatureSpec,
        embedding_dim: int,
        layers: int,
        heads: int,
        activation: str,
        orthogonal: bool,
        edge_embedding_dim: int,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.feature_spec = feature_spec
        self.output_dim = embedding_dim
        self.ego_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.defender_encoder = EntityEncoder(12, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(6, embedding_dim, activation, orthogonal)
        self.layers = nn.ModuleList(
            MAGATRelationLayer(embedding_dim, edge_embedding_dim, heads, activation, orthogonal)
            for _ in range(layers)
        )
        self.last_attention_weights: Tensor | None = None
        self.last_attention_mask: Tensor | None = None
        self.last_relation_types: Tensor | None = None

    def forward(self, observations: Tensor) -> Tensor:
        structured = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        graph = build_local_actor_graph(structured, self.feature_spec, "relation_full")
        ego = self.ego_encoder(graph.ego_features)
        defenders = self.defender_encoder(graph.defender_features, graph.defender_mask)
        attackers = self.attacker_encoder(graph.attacker_features, graph.attacker_mask)
        asset = self.asset_encoder(graph.asset_features)
        for layer in self.layers:
            ego, weights, mask, relation_types = layer(
                ego,
                defenders,
                graph.dd_edge_mask,
                attackers,
                graph.da_edge_mask,
                asset,
                graph.dd_edge_features,
                graph.da_edge_features,
            )
        self.last_attention_weights = weights.detach()
        self.last_attention_mask = mask.detach()
        self.last_relation_types = relation_types.detach()
        return ego

    def diagnostics(self) -> dict[str, float]:
        if self.last_attention_weights is None or self.last_attention_mask is None:
            return {}
        weights = self.last_attention_weights
        mean_weights = weights.mean(dim=1)
        entropy = -(weights.clamp_min(1e-12).log() * weights).sum(dim=-1).mean()
        result = {
            "attention_entropy": float(entropy),
            "attention_mean_maximum_weight": float(weights.max(dim=-1).values.mean()),
            "attention_valid_candidate_relations": float(
                self.last_attention_mask.sum(-1).float().mean()
            ),
        }
        assert self.last_relation_types is not None
        for index, name in enumerate(("teammate", "attacker", "asset")):
            selected = self.last_relation_types == index
            result[f"attention_mass_{name}"] = float(mean_weights[:, selected].sum(-1).mean())
        return result
