"""CPU-first preallocated rollout buffer."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from uav_swarm_defense.algorithms.gae import compute_gae
from uav_swarm_defense.buffers.minibatches import shuffled_minibatches


@dataclass(frozen=True)
class RolloutBatch:
    """Flat active samples used by one PPO minibatch."""

    observations: Tensor
    ego_features: Tensor
    centralized_states: Tensor
    actions: Tensor
    pre_tanh_actions: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    active_masks: Tensor


class RolloutBuffer:
    """Store fixed-shape transitions as CPU float tensors."""

    def __init__(
        self,
        steps: int,
        num_envs: int,
        num_agents: int,
        observation_dim: int,
        ego_dim: int,
        state_dim: int,
        action_dim: int,
    ) -> None:
        self.shape = (steps, num_envs, num_agents)
        self.observations = torch.zeros(*self.shape, observation_dim)
        self.ego_features = torch.zeros(*self.shape, ego_dim)
        self.centralized_states = torch.zeros(steps, num_envs, state_dim)
        self.actions = torch.zeros(*self.shape, action_dim)
        self.pre_tanh_actions = torch.zeros(*self.shape, action_dim)
        self.old_log_probs = torch.zeros(*self.shape)
        self.value_predictions = torch.zeros(*self.shape)
        self.rewards = torch.zeros(*self.shape)
        self.terminations = torch.zeros(*self.shape)
        self.truncations = torch.zeros(*self.shape)
        self.active_masks = torch.zeros(*self.shape)
        self.truncation_values = torch.zeros(*self.shape)
        self.advantages = torch.zeros(*self.shape)
        self.returns = torch.zeros(*self.shape)
        self.position = 0

    def add(
        self,
        observations: Tensor,
        ego_features: Tensor,
        centralized_states: Tensor,
        actions: Tensor,
        pre_tanh_actions: Tensor,
        old_log_probs: Tensor,
        values: Tensor,
        rewards: Tensor,
        terminations: Tensor,
        truncations: Tensor,
        active_masks: Tensor,
        truncation_values: Tensor | None = None,
    ) -> None:
        """Validate and insert one vectorized transition."""
        if self.position >= self.shape[0]:
            raise RuntimeError("rollout buffer is full")
        expected = self.shape[1:]
        named = {
            "observations": (observations, (*expected, self.observations.shape[-1])),
            "ego_features": (ego_features, (*expected, self.ego_features.shape[-1])),
            "actions": (actions, (*expected, self.actions.shape[-1])),
            "pre_tanh_actions": (
                pre_tanh_actions,
                (*expected, self.actions.shape[-1]),
            ),
            "old_log_probs": (old_log_probs, expected),
            "values": (values, expected),
            "rewards": (rewards, expected),
            "terminations": (terminations, expected),
            "truncations": (truncations, expected),
            "active_masks": (active_masks, expected),
        }
        for name, (value, shape) in named.items():
            if tuple(value.shape) != shape:
                raise ValueError(f"{name} has shape {tuple(value.shape)}, expected {shape}")
        if tuple(centralized_states.shape) != (
            self.shape[1],
            self.centralized_states.shape[-1],
        ):
            raise ValueError("centralized_states has an unexpected shape")
        index = self.position
        self.observations[index].copy_(observations.detach().cpu())
        self.ego_features[index].copy_(ego_features.detach().cpu())
        self.centralized_states[index].copy_(centralized_states.detach().cpu())
        self.actions[index].copy_(actions.detach().cpu())
        self.pre_tanh_actions[index].copy_(pre_tanh_actions.detach().cpu())
        self.old_log_probs[index].copy_(old_log_probs.detach().cpu())
        self.value_predictions[index].copy_(values.detach().cpu())
        self.rewards[index].copy_(rewards.detach().cpu())
        self.terminations[index].copy_(terminations.detach().cpu())
        self.truncations[index].copy_(truncations.detach().cpu())
        self.active_masks[index].copy_(active_masks.detach().cpu())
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
        """Compute returns after a complete rollout."""
        if self.position != self.shape[0]:
            raise RuntimeError("cannot finish a partially filled rollout")
        self.advantages, self.returns = compute_gae(
            self.rewards,
            self.value_predictions,
            self.terminations,
            self.truncations,
            self.active_masks,
            final_values.detach().cpu(),
            gamma,
            gae_lambda,
            self.truncation_values,
            normalize_advantages,
        )

    def minibatches(self, num_minibatches: int, seed: int) -> list[RolloutBatch]:
        """Flatten and return active samples in deterministic shuffled batches."""
        valid = torch.nonzero(self.active_masks.reshape(-1).bool(), as_tuple=False).flatten()
        indexes = shuffled_minibatches(valid, num_minibatches, seed)
        states = (
            self.centralized_states[:, :, None, :]
            .expand(-1, -1, self.shape[2], -1)
            .reshape(-1, self.centralized_states.shape[-1])
        )

        def flat(value: Tensor) -> Tensor:
            return value.reshape(-1, *value.shape[3:])

        return [
            RolloutBatch(
                observations=flat(self.observations)[batch],
                ego_features=flat(self.ego_features)[batch],
                centralized_states=states[batch],
                actions=flat(self.actions)[batch],
                pre_tanh_actions=flat(self.pre_tanh_actions)[batch],
                old_log_probs=self.old_log_probs.reshape(-1)[batch],
                old_values=self.value_predictions.reshape(-1)[batch],
                advantages=self.advantages.reshape(-1)[batch],
                returns=self.returns.reshape(-1)[batch],
                active_masks=self.active_masks.reshape(-1)[batch],
            )
            for batch in indexes
        ]

    def diagnostics(self) -> dict[str, float]:
        """Return simple auditable storage diagnostics."""
        return {
            "active_fraction": float(self.active_masks.mean()),
            "mean_reward": float(self.rewards.mean()),
            "mean_advantage": float(self.advantages[self.active_masks.bool()].mean()),
        }
