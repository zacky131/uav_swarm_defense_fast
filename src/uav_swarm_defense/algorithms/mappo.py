"""Parameter-shared Multi-Agent PPO with centralized critic."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.buffers.rollout_buffer import RolloutBatch
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.networks.centralized_critic import CentralizedCritic
from uav_swarm_defense.networks.graph_critic import GraphTeamCritic
from uav_swarm_defense.networks.mappo_critics import (
    EntityPooledCritic,
    NormalizedCentralizedCritic,
    TeamValueCritic,
)


class MAPPO(IPPO):
    """Local shared actor with agent-conditioned centralized shared critic."""

    algorithm = "mappo"

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        state_dim: int,
        ego_dim: int,
        config: TrainingConfig,
        device: torch.device,
        max_defenders: int | None = None,
        max_attackers: int | None = None,
        environment_config: EnvironmentConfig | None = None,
    ) -> None:
        super().__init__(
            observation_dim,
            action_dim,
            config,
            device,
            environment_config,
        )
        self.state_dim = state_dim
        self.ego_dim = ego_dim
        self.critic_variant = config.critic_variant
        self.critic = self._build_critic(state_dim, ego_dim, max_defenders, max_attackers).to(
            device
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate,
            eps=config.adam_epsilon,
        )

    def _build_critic(
        self,
        state_dim: int,
        ego_dim: int,
        max_defenders: int | None,
        max_attackers: int | None,
    ) -> nn.Module:
        common = (
            self.config.hidden_sizes,
            self.config.activation,
            self.config.orthogonal_initialization,
            self.config.critic_output_gain,
        )
        if self.config.critic_encoder == "graph_team_value":
            if max_defenders is None or max_attackers is None:
                raise ValueError("graph team critic requires maximum entity counts")
            return GraphTeamCritic(
                max_defenders,
                max_attackers,
                self.config.graph_embedding_dim,
                self.config.hidden_sizes,
                self.config.activation,
                self.config.orthogonal_initialization,
                self.config.critic_output_gain,
            )
        if self.config.critic_encoder == "m1_agent_conditioned":
            return CentralizedCritic(state_dim, ego_dim, *common)
        if self.config.critic_encoder == "m2_team_value":
            return TeamValueCritic(state_dim, *common)
        if self.critic_variant == "agent_conditioned":
            return CentralizedCritic(state_dim, ego_dim, *common)
        if self.critic_variant == "team_value":
            return TeamValueCritic(state_dim, *common)
        if self.critic_variant == "normalized_agent_conditioned":
            return NormalizedCentralizedCritic(
                state_dim,
                ego_dim,
                *common,
                normalization_clip=self.config.critic_normalization_clip,
            )
        if max_defenders is None or max_attackers is None:
            raise ValueError("entity_pooled critic requires maximum entity counts")
        return EntityPooledCritic(
            state_dim,
            ego_dim,
            max_defenders,
            max_attackers,
            *common,
        )

    def values(self, observations: Tensor, states: Tensor, ego_features: Tensor) -> Tensor:
        """Estimate values from state replicated per agent plus local ego."""
        del observations
        agents = ego_features.shape[-2]
        if self._uses_team_value():
            team_values = self.critic(states)
            return team_values[..., None].expand(*team_values.shape, agents)
        expanded_states = states[..., None, :].expand(*states.shape[:-1], agents, -1)
        if (
            self.critic_variant == "normalized_agent_conditioned"
            and self.critic.training
            and isinstance(self.critic, NormalizedCentralizedCritic)
        ):
            self.critic.update_normalization(expanded_states, ego_features)
        return self.critic(expanded_states, ego_features)

    def batch_values(self, batch: RolloutBatch) -> Tensor:
        """Evaluate one centralized-critic minibatch."""
        states = batch.centralized_states.to(self.device)
        if self._uses_team_value():
            return self.critic(states)
        return self.critic(states, batch.ego_features.to(self.device))

    def _uses_team_value(self) -> bool:
        return self.critic_variant == "team_value" or self.config.critic_encoder in {
            "m2_team_value",
            "graph_team_value",
        }
