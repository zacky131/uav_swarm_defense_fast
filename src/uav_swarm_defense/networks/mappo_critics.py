"""Controlled non-graph centralized critic variants for MAPPO diagnostics."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.mlp import build_mlp


class TeamValueCritic(nn.Module):
    """Estimate one shared team value from the centralized state."""

    def __init__(
        self,
        state_dim: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.input_dim = state_dim
        self.network = build_mlp(state_dim, hidden_sizes, 1, activation, output_gain, orthogonal)

    def forward(self, states: Tensor, ego_features: Tensor | None = None) -> Tensor:
        """Return a value for each input state; ego features are intentionally ignored."""
        del ego_features
        return self.network(states).squeeze(-1)


class RunningInputNormalizer(nn.Module):
    """Serializable running mean and variance for critic inputs only."""

    def __init__(self, input_dim: int, clip: float = 10.0, epsilon: float = 1e-4) -> None:
        super().__init__()
        self.clip = clip
        self.running_mean: Tensor
        self.running_variance: Tensor
        self.running_count: Tensor
        self.register_buffer("running_mean", torch.zeros(input_dim, dtype=torch.float64))
        self.register_buffer("running_variance", torch.ones(input_dim, dtype=torch.float64))
        self.register_buffer("running_count", torch.tensor(epsilon, dtype=torch.float64))

    @torch.no_grad()
    def update(self, values: Tensor) -> None:
        """Update statistics from one batch of training-only critic inputs."""
        values64 = (
            values.detach()
            .reshape(-1, values.shape[-1])
            .to(device=self.running_mean.device, dtype=torch.float64)
        )
        if values64.shape[0] == 0:
            return
        batch_mean = values64.mean(dim=0)
        batch_variance = values64.var(dim=0, unbiased=False)
        batch_count = torch.tensor(
            float(values64.shape[0]), device=values64.device, dtype=torch.float64
        )
        delta = batch_mean - self.running_mean
        total = self.running_count + batch_count
        updated_mean = self.running_mean + delta * batch_count / total
        moment = self.running_variance * self.running_count
        moment += batch_variance * batch_count
        moment += delta.square() * self.running_count * batch_count / total
        self.running_mean.copy_(updated_mean)
        self.running_variance.copy_(moment / total)
        self.running_count.copy_(total)

    def forward(self, values: Tensor) -> Tensor:
        """Normalize without updating statistics."""
        mean = self.running_mean.to(dtype=values.dtype)
        variance = self.running_variance.to(dtype=values.dtype)
        normalized = (values - mean) / torch.sqrt(variance + 1e-8)
        return normalized.clamp(-self.clip, self.clip)


class NormalizedCentralizedCritic(nn.Module):
    """Agent-conditioned critic with training-only input normalization."""

    def __init__(
        self,
        state_dim: int,
        ego_dim: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
        normalization_clip: float = 10.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.ego_dim = ego_dim
        self.input_dim = state_dim + ego_dim
        self.normalizer = RunningInputNormalizer(self.input_dim, normalization_clip)
        self.network = build_mlp(
            self.input_dim, hidden_sizes, 1, activation, output_gain, orthogonal
        )

    def critic_inputs(self, states: Tensor, ego_features: Tensor) -> Tensor:
        """Concatenate state and ego inputs in the stable critic order."""
        return torch.cat((states, ego_features), dim=-1)

    @torch.no_grad()
    def update_normalization(self, states: Tensor, ego_features: Tensor) -> None:
        """Update normalization from rollout training data."""
        self.normalizer.update(self.critic_inputs(states, ego_features))

    def forward(self, states: Tensor, ego_features: Tensor) -> Tensor:
        """Evaluate using frozen current statistics."""
        inputs = self.normalizer(self.critic_inputs(states, ego_features))
        return self.network(inputs).squeeze(-1)


class EntityPooledCritic(nn.Module):
    """Permutation-invariant entity-pooled critic without graph operations."""

    defender_entity_dim = 10
    attacker_entity_dim = 10
    asset_dim = 8

    def __init__(
        self,
        state_dim: int,
        ego_dim: int,
        max_defenders: int,
        max_attackers: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        expected = (
            max_defenders * self.defender_entity_dim
            + max_attackers * self.attacker_entity_dim
            + self.asset_dim
        )
        if state_dim != expected:
            raise ValueError(f"entity critic expected state_dim={expected}, received {state_dim}")
        self.state_dim = state_dim
        self.ego_dim = ego_dim
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        embedding_dim = hidden_sizes[0]
        tail_hidden = hidden_sizes[1:] or [embedding_dim]
        self.defender_encoder = build_mlp(
            self.defender_entity_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.attacker_encoder = build_mlp(
            self.attacker_entity_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.asset_encoder = build_mlp(
            self.asset_dim,
            [embedding_dim],
            embedding_dim,
            activation,
            1.0,
            orthogonal,
        )
        self.input_dim = embedding_dim * 3 + ego_dim
        self.value_head = build_mlp(
            self.input_dim,
            tail_hidden,
            1,
            activation,
            output_gain,
            orthogonal,
        )

    @staticmethod
    def _masked_mean(encoded: Tensor, mask: Tensor) -> Tensor:
        weights = mask.to(dtype=encoded.dtype).unsqueeze(-1)
        total = (encoded * weights).sum(dim=-2)
        return total / weights.sum(dim=-2).clamp_min(1.0)

    def split_state(self, states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Split the documented centralized state entity blocks."""
        defender_end = self.max_defenders * self.defender_entity_dim
        attacker_end = defender_end + self.max_attackers * self.attacker_entity_dim
        defenders = states[..., :defender_end].reshape(
            *states.shape[:-1], self.max_defenders, self.defender_entity_dim
        )
        attackers = states[..., defender_end:attacker_end].reshape(
            *states.shape[:-1], self.max_attackers, self.attacker_entity_dim
        )
        return defenders, attackers, states[..., attacker_end:]

    def forward(self, states: Tensor, ego_features: Tensor) -> Tensor:
        """Pool active defenders and attackers with explicit state masks."""
        defenders, attackers, asset = self.split_state(states)
        defender_mask = defenders[..., 8] > 0.5
        attacker_mask = attackers[..., 7] > 0.5
        pooled_defenders = self._masked_mean(self.defender_encoder(defenders), defender_mask)
        pooled_attackers = self._masked_mean(self.attacker_encoder(attackers), attacker_mask)
        asset_embedding = self.asset_encoder(asset)
        combined = torch.cat(
            (pooled_defenders, pooled_attackers, ego_features, asset_embedding), dim=-1
        )
        return self.value_head(combined).squeeze(-1)
