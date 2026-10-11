"""Custom padded/masked relation blocks without PyTorch Geometric."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.entity_encoders import masked_aggregate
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
        shared_relation_map: bool = False,
        aggregation: str = "masked_mean",
    ) -> None:
        super().__init__()
        self.shared_relation_map = shared_relation_map
        self.aggregation = aggregation
        if shared_relation_map:
            if dd_edge_dim != da_edge_dim:
                raise ValueError("shared relation processing requires equal DD and AD edge widths")
            self.shared_edge_encoder = build_mlp(
                dd_edge_dim,
                [edge_embedding_dim],
                edge_embedding_dim,
                activation,
                1.0,
                orthogonal,
            )
            self.shared_message = build_mlp(
                embedding_dim * 2 + edge_embedding_dim,
                [embedding_dim],
                embedding_dim,
                activation,
                1.0,
                orthogonal,
            )
        else:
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

    def relation_edge_encoder(self, relation_type: str) -> nn.Module:
        """Return the trainable edge map used by one semantic relation."""
        if self.shared_relation_map:
            return self.shared_edge_encoder
        return self.dd_edge_encoder if relation_type == "dd" else self.da_edge_encoder

    def relation_message(self, relation_type: str) -> nn.Module:
        """Return the trainable message map used by one semantic relation."""
        if self.shared_relation_map:
            return self.shared_message
        return self.dd_message if relation_type == "dd" else self.da_message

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
        updated, _, _ = self.forward_with_messages(
            ego,
            defenders,
            defender_mask,
            attackers,
            attacker_mask,
            asset,
            dd_edges,
            da_edges,
        )
        return updated

    def forward_with_messages(
        self,
        ego: Tensor,
        defenders: Tensor,
        defender_mask: Tensor,
        attackers: Tensor,
        attacker_mask: Tensor,
        asset: Tensor,
        dd_edges: Tensor,
        da_edges: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Apply one layer and expose its typed pre-aggregation messages.

        This evaluation-facing path shares every operation with :meth:`forward`.
        Returning the message tensors does not register hooks or modify either
        parameters or actor outputs.
        """
        dd_ego = ego.unsqueeze(-2).expand(*defenders.shape[:-1], ego.shape[-1])
        da_ego = ego.unsqueeze(-2).expand(*attackers.shape[:-1], ego.shape[-1])
        dd_edge_embeddings = self.relation_edge_encoder("dd")(dd_edges)
        da_edge_embeddings = self.relation_edge_encoder("da")(da_edges)
        dd_messages = self.relation_message("dd")(
            torch.cat((defenders, dd_ego, dd_edge_embeddings), dim=-1)
        )
        da_messages = self.relation_message("da")(
            torch.cat((attackers, da_ego, da_edge_embeddings), dim=-1)
        )
        asset_message = self.asset_message(torch.cat((asset, ego), dim=-1))
        combined = torch.cat(
            (
                ego,
                masked_aggregate(dd_messages, defender_mask, self.aggregation),
                masked_aggregate(da_messages, attacker_mask, self.aggregation),
                asset_message,
            ),
            dim=-1,
        )
        updated = self.normalization(ego + self.update(combined))
        return updated, dd_messages, da_messages
