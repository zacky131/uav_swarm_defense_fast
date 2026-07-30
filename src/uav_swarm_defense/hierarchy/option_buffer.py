"""Separate rollout storage for option-level categorical PPO."""

from __future__ import annotations

import torch
from torch import Tensor

from uav_swarm_defense.buffers.minibatches import shuffled_minibatches
from uav_swarm_defense.hierarchy.option_gae import compute_option_gae
from uav_swarm_defense.hierarchy.schema import OptionBatch


class OptionRolloutBuffer:
    """Preallocated option transitions, independent from continuous rollouts."""

    def __init__(
        self,
        options: int,
        num_envs: int,
        num_agents: int,
        observation_dim: int,
        state_dim: int,
        target_count: int,
        role_count: int,
    ) -> None:
        shape = (options, num_envs, num_agents)
        self.shape = shape
        self.observations = torch.zeros(*shape, observation_dim)
        self.centralized_states = torch.zeros(options, num_envs, state_dim)
        self.target_masks = torch.zeros(*shape, target_count, dtype=torch.bool)
        self.role_masks = torch.zeros(*shape, role_count, dtype=torch.bool)
        self.targets = torch.zeros(*shape, dtype=torch.long)
        self.roles = torch.zeros(*shape, dtype=torch.long)
        self.old_log_probs = torch.zeros(*shape)
        self.values = torch.zeros(*shape)
        self.rewards = torch.zeros(*shape)
        self.terminations = torch.zeros(*shape)
        self.truncations = torch.zeros(*shape)
        self.active_masks = torch.zeros(*shape)
        self.durations = torch.ones(*shape)
        self.truncation_values = torch.zeros(*shape)
        self.advantages = torch.zeros(*shape)
        self.returns = torch.zeros(*shape)
        self.position = 0

    def add(
        self,
        observations: Tensor,
        centralized_states: Tensor,
        target_masks: Tensor,
        role_masks: Tensor,
        targets: Tensor,
        roles: Tensor,
        old_log_probs: Tensor,
        values: Tensor,
        rewards: Tensor,
        terminations: Tensor,
        truncations: Tensor,
        active_masks: Tensor,
        durations: Tensor,
        truncation_values: Tensor | None = None,
    ) -> None:
        """Insert one complete option boundary."""
        if self.position >= self.shape[0]:
            raise RuntimeError("option rollout buffer is full")
        index = self.position
        items = (
            (self.observations[index], observations),
            (self.centralized_states[index], centralized_states),
            (self.target_masks[index], target_masks),
            (self.role_masks[index], role_masks),
            (self.targets[index], targets),
            (self.roles[index], roles),
            (self.old_log_probs[index], old_log_probs),
            (self.values[index], values),
            (self.rewards[index], rewards),
            (self.terminations[index], terminations),
            (self.truncations[index], truncations),
            (self.active_masks[index], active_masks),
            (self.durations[index], durations),
        )
        for destination, source in items:
            if destination.shape != source.shape:
                raise ValueError(
                    f"option field has shape {tuple(source.shape)}, "
                    f"expected {tuple(destination.shape)}"
                )
            destination.copy_(source.detach().cpu())
        if truncation_values is not None:
            self.truncation_values[index].copy_(truncation_values.detach().cpu())
        self.position += 1

    def finish(
        self,
        final_values: Tensor,
        gamma: float,
        gae_lambda: float,
        normalize_advantages: bool,
    ) -> None:
        """Compute option-level returns with duration-aware discounting."""
        if self.position != self.shape[0]:
            raise RuntimeError("cannot finish a partial option rollout")
        self.advantages, self.returns = compute_option_gae(
            self.rewards,
            self.values,
            self.terminations,
            self.truncations,
            self.active_masks,
            self.durations,
            final_values.detach().cpu(),
            gamma,
            gae_lambda,
            self.truncation_values,
            normalize_advantages,
        )

    def minibatches(self, count: int, seed: int) -> list[OptionBatch]:
        """Return deterministic shuffled active option samples."""
        valid = torch.nonzero(self.active_masks.reshape(-1).bool()).flatten()
        indexes = shuffled_minibatches(valid, count, seed)
        states = (
            self.centralized_states[:, :, None, :]
            .expand(-1, -1, self.shape[2], -1)
            .reshape(-1, self.centralized_states.shape[-1])
        )

        def flat(value: Tensor) -> Tensor:
            return value.reshape(-1, *value.shape[3:])

        return [
            OptionBatch(
                flat(self.observations)[batch],
                states[batch],
                flat(self.target_masks)[batch],
                flat(self.role_masks)[batch],
                self.targets.reshape(-1)[batch],
                self.roles.reshape(-1)[batch],
                self.old_log_probs.reshape(-1)[batch],
                self.values.reshape(-1)[batch],
                self.advantages.reshape(-1)[batch],
                self.returns.reshape(-1)[batch],
                self.active_masks.reshape(-1)[batch],
            )
            for batch in indexes
        ]
