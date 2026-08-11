"""Custom padded/masked relation blocks without PyTorch Geometric."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.entity_encoders import finite_masked_mean
from uav_swarm_defense.networks.mlp import build_mlp


class RelationUpdateBlock(nn.Module):
    """Aggregate relation-specific source messages into one ego embedding."""

    def __init__(
        self,
        embedding_dim: int,
        dd_edge_dim: int,
        da_edge_dim: int,
        edge_embedding_dim: int,
        activation: str,
        orthogonal: bool,
    ) -> None:
        super().__init__()
        self.dd_edge_encoder = build_mlp(
            dd_edge_dim,
            [edge_embedding_dim],
            edge_embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.da_edge_encoder = build_mlp(
            da_edge_dim,
            [edge_embedding_dim],
            edge_embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.dd_message = build_mlp(
            embedding_dim * 2 + edge_embedding_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.da_message = build_mlp(
            embedding_dim * 2 + edge_embedding_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.asset_message = build_mlp(
            embedding_dim * 2,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.update = build_mlp(
            embedding_dim * 4,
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
    ) -> Tensor:
        """Apply one residual message-passing layer."""
        dd_ego = ego.unsqueeze(-2).expand(*defenders.shape[:-1], ego.shape[-1])
        da_ego = ego.unsqueeze(-2).expand(*attackers.shape[:-1], ego.shape[-1])
        dd_edge_embeddings = self.dd_edge_encoder(dd_edges)
        da_edge_embeddings = self.da_edge_encoder(da_edges)
        dd_messages = self.dd_message(torch.cat((defenders, dd_ego, dd_edge_embeddings), dim=-1))
        da_messages = self.da_message(torch.cat((attackers, da_ego, da_edge_embeddings), dim=-1))
        asset_message = self.asset_message(torch.cat((asset, ego), dim=-1))
        combined = torch.cat(
            (
                ego,
                finite_masked_mean(dd_messages, defender_mask),
                finite_masked_mean(da_messages, attacker_mask),
                asset_message,
            ),
            dim=-1,
        )
        return self.normalization(ego + self.update(combined))
