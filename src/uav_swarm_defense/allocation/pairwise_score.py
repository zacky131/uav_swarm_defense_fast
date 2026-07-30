"""Capacity-shared pairwise compatibility scores for structured matching."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.allocation.projection import allocation_mask
from uav_swarm_defense.allocation.schema import ObservableAllocationState
from uav_swarm_defense.networks.mlp import build_mlp


class PairwiseScoreNetwork(nn.Module):
    """Score each defender-threat pair without a fixed-capacity output head."""

    def __init__(
        self,
        defender_dim: int = 20,
        threat_dim: int = 8,
        hidden_size: int = 64,
    ) -> None:
        super().__init__()
        self.defender_dim = defender_dim
        self.threat_dim = threat_dim
        self.hidden_size = hidden_size
        pair_dim = defender_dim + 2 * threat_dim + 4
        self.pair = build_mlp(pair_dim, [hidden_size, hidden_size], 1, "tanh", 0.5, True)
        self.dummy = build_mlp(
            defender_dim + 1,
            [hidden_size],
            1,
            "tanh",
            0.5,
            True,
        )

    def forward(self, state: ObservableAllocationState) -> Tensor:
        """Return real-target and private-dummy scores for one scenario."""
        defender = state.defenders.features
        threat = state.threats.features
        defenders, threats = defender.shape[0], threat.shape[0]
        if defender.shape[-1] != self.defender_dim or threat.shape[-1] != self.threat_dim:
            raise ValueError("observable feature schema does not match pairwise checkpoint")
        global_threat = (threat * state.threats.valid_mask[:, None]).sum(
            dim=0
        ) / state.threats.valid_mask.sum().clamp_min(1)
        relative = threat[None, :, :2] - defender[:, None, :2]
        previous_indicator = (
            state.previous_assignment[:, None]
            == torch.arange(threats, device=defender.device)[None, :]
        )
        pair_features = torch.cat(
            (
                defender[:, None, :].expand(-1, threats, -1),
                threat[None, :, :].expand(defenders, -1, -1),
                relative,
                previous_indicator.to(defender.dtype).unsqueeze(-1),
                state.assignment_age[:, None, None].expand(-1, threats, -1),
                global_threat[None, None, :].expand(defenders, threats, -1),
            ),
            dim=-1,
        )
        real_scores = self.pair(pair_features).squeeze(-1)
        dummy_scores = self.dummy(
            torch.cat((defender, state.assignment_age[:, None]), dim=-1)
        ).squeeze(-1)
        scores = defender.new_full((defenders, threats + defenders), -torch.inf)
        scores[:, :threats] = real_scores
        rows = torch.arange(defenders, device=defender.device)
        scores[rows, threats + rows] = dummy_scores
        return scores.masked_fill(~allocation_mask(state).to(scores.device), -torch.inf)

    def schema(self) -> dict[str, int | str]:
        """Return capacity-independent checkpoint compatibility fields."""
        return {
            "component": "stage4c_pairwise_score",
            "defender_dim": self.defender_dim,
            "threat_dim": self.threat_dim,
            "hidden_size": self.hidden_size,
        }
