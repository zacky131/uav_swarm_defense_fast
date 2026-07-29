"""Capacity-invariant centralized graph team-value critic."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.global_graph import global_critic_graph_from_state
from uav_swarm_defense.networks.entity_encoders import EntityEncoder, finite_masked_mean
from uav_swarm_defense.networks.mlp import build_mlp


class GraphTeamCritic(nn.Module):
    """Pool global entities and defender-attacker relations into one team value."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int,
        hidden_sizes: list[int],
        activation: str,
        orthogonal: bool,
        output_gain: float,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.input_dim = embedding_dim * 4
        self.defender_encoder = EntityEncoder(10, embedding_dim, activation, orthogonal)
        self.attacker_encoder = EntityEncoder(10, embedding_dim, activation, orthogonal)
        self.asset_encoder = EntityEncoder(8, embedding_dim, activation, orthogonal)
        self.relation_encoder = EntityEncoder(5, embedding_dim, activation, orthogonal)
        self.value_head = build_mlp(
            self.input_dim,
            hidden_sizes,
            1,
            activation,
            output_gain,
            orthogonal,
        )

    def forward(self, states: Tensor, ego_features: Tensor | None = None) -> Tensor:
        """Use global state only; local ego is intentionally ignored."""
        del ego_features
        graph = global_critic_graph_from_state(states, self.max_defenders, self.max_attackers)
        defenders = self.defender_encoder(graph.defender_features, graph.defender_mask)
        attackers = self.attacker_encoder(graph.attacker_features, graph.attacker_mask)
        relation = self.relation_encoder(
            graph.relation_features["defender_attacker"],
            graph.relation_masks["defender_attacker"],
        )
        relation_mask = graph.relation_masks["defender_attacker"].reshape(*states.shape[:-1], -1)
        relation = relation.reshape(*states.shape[:-1], -1, relation.shape[-1])
        pooled = torch.cat(
            (
                finite_masked_mean(defenders, graph.defender_mask),
                finite_masked_mean(attackers, graph.attacker_mask),
                finite_masked_mean(relation, relation_mask),
                self.asset_encoder(graph.asset_features),
            ),
            dim=-1,
        )
        return self.value_head(pooled).squeeze(-1)
