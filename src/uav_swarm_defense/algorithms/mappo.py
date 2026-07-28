"""Parameter-shared Multi-Agent PPO with centralized critic."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.buffers.rollout_buffer import RolloutBatch
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.networks.centralized_critic import CentralizedCritic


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
    ) -> None:
        super().__init__(observation_dim, action_dim, config, device)
        self.state_dim = state_dim
        self.ego_dim = ego_dim
        self.critic = CentralizedCritic(
            state_dim,
            ego_dim,
            config.hidden_sizes,
            config.activation,
            config.orthogonal_initialization,
            config.critic_output_gain,
        ).to(device)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate,
            eps=config.adam_epsilon,
        )

    def values(self, observations: Tensor, states: Tensor, ego_features: Tensor) -> Tensor:
        """Estimate values from state replicated per agent plus local ego."""
        del observations
        agents = ego_features.shape[-2]
        expanded_states = states[..., None, :].expand(*states.shape[:-1], agents, -1)
        return self.critic(expanded_states, ego_features)

    def batch_values(self, batch: RolloutBatch) -> Tensor:
        """Evaluate one centralized-critic minibatch."""
        return self.critic(
            batch.centralized_states.to(self.device),
            batch.ego_features.to(self.device),
        )
