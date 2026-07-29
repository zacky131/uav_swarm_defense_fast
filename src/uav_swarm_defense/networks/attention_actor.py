"""Masked learned-attention local actor encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.networks.entity_encoders import EntityEncoder


class AttentionActorEncoder(nn.Module):
    """Attend from ego to locally observed entities without communication claims."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int = 64,
        heads: int = 4,
        activation: str = "tanh",
        orthogonal: bool = True,
    ) -> None:
        super().__init__()
        if embedding_dim % heads:
            raise ValueError("attention embedding dimension must be divisible by heads")
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.output_dim = embedding_dim
        self.ego_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.defender_encoder = EntityEncoder(12, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(6, embedding_dim, activation, orthogonal)
        self.attention = nn.MultiheadAttention(embedding_dim, heads, batch_first=True)
        self.normalization = nn.LayerNorm(embedding_dim)
        self.last_attention_entropy = torch.tensor(0.0)

    def forward(self, observations: Tensor) -> Tensor:
        """Return an ego query updated by observed entity attention."""
        batch = structured_actor_batch_from_flat(
            observations, self.max_defenders, self.max_attackers
        )
        ego = self.ego_encoder(batch.ego_features)
        defenders = self.defender_encoder(batch.defender_features, batch.defender_mask)
        attackers = self.attacker_encoder(batch.attacker_features, batch.attacker_mask)
        asset = self.asset_encoder(batch.asset_features).unsqueeze(1)
        entities = torch.cat((defenders, attackers, asset), dim=1)
        valid = torch.cat(
            (
                batch.defender_mask,
                batch.attacker_mask,
                torch.ones(
                    observations.shape[0],
                    1,
                    dtype=torch.bool,
                    device=observations.device,
                ),
            ),
            dim=1,
        )
        attended, weights = self.attention(
            ego.unsqueeze(1),
            entities,
            entities,
            key_padding_mask=~valid,
            need_weights=True,
        )
        probabilities = weights.clamp_min(1e-8)
        self.last_attention_entropy = (
            -(probabilities * probabilities.log()).sum(dim=-1).mean().detach()
        )
        return self.normalization(ego + attended.squeeze(1))
