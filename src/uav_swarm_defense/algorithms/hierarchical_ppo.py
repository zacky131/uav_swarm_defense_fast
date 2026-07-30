"""Separate categorical PPO optimizer for tactical options."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor

from uav_swarm_defense.algorithms.ppo_losses import (
    clipped_value_loss,
    explained_variance,
    masked_mean,
    policy_loss,
)
from uav_swarm_defense.hierarchy.high_level_critic import HighLevelGraphCritic
from uav_swarm_defense.hierarchy.option_buffer import OptionRolloutBuffer
from uav_swarm_defense.hierarchy.target_actor import HierarchicalActor


@dataclass(frozen=True)
class HierarchicalPPOConfig:
    """Small explicit option-policy PPO configuration."""

    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    clip_coefficient: float = 0.2
    value_clip_coefficient: float = 0.2
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 4
    seed: int = 0


class HierarchicalPPO:
    """Option-level PPO with optimizers separate from the motion controller."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        config: HierarchicalPPOConfig,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.actor = HierarchicalActor(max_defenders, max_attackers).to(device)
        self.critic = HighLevelGraphCritic(
            max_defenders,
            max_attackers,
            64,
            [128, 128],
            "tanh",
            True,
            1.0,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.actor_learning_rate,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate,
        )

    @torch.no_grad()
    def values(self, states: Tensor, agents: int) -> Tensor:
        """Expand centralized team option values over homogeneous agents."""
        values = self.critic(states.to(self.device))
        return values[..., None].expand(*values.shape, agents)

    def update(
        self,
        buffer: OptionRolloutBuffer,
        update_index: int,
    ) -> dict[str, float]:
        """Optimize categorical actor and centralized option critic."""
        totals = {
            "high_policy_loss": 0.0,
            "high_value_loss": 0.0,
            "high_entropy": 0.0,
            "high_approx_kl": 0.0,
            "high_explained_variance": 0.0,
            "high_actor_gradient_norm": 0.0,
            "high_critic_gradient_norm": 0.0,
        }
        updates = 0
        for epoch in range(self.config.update_epochs):
            batches = buffer.minibatches(
                self.config.num_minibatches,
                self.config.seed + 1009 * update_index + epoch,
            )
            for batch in batches:
                observations = batch.observations.to(self.device)
                masks = batch.active_masks.to(self.device)
                new_log_probs, entropy_values = self.actor.evaluate(
                    observations,
                    batch.target_masks.to(self.device),
                    batch.role_masks.to(self.device),
                    batch.targets.to(self.device),
                    batch.roles.to(self.device),
                )
                actor_loss, approx_kl, _old_kl, _clip_fraction = policy_loss(
                    new_log_probs,
                    batch.old_log_probs.to(self.device),
                    batch.advantages.to(self.device),
                    masks,
                    self.config.clip_coefficient,
                )
                entropy = masked_mean(entropy_values, masks)
                objective = actor_loss - self.config.entropy_coefficient * entropy
                if not torch.isfinite(objective):
                    raise FloatingPointError("non-finite hierarchical actor loss")
                self.actor_optimizer.zero_grad(set_to_none=True)
                objective.backward()
                actor_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.config.max_gradient_norm,
                )
                self.actor_optimizer.step()

                new_values = self.critic(batch.centralized_states.to(self.device))
                value_loss = clipped_value_loss(
                    new_values,
                    batch.old_values.to(self.device),
                    batch.returns.to(self.device),
                    masks,
                    self.config.value_clip_coefficient,
                )
                if not torch.isfinite(value_loss):
                    raise FloatingPointError("non-finite hierarchical critic loss")
                self.critic_optimizer.zero_grad(set_to_none=True)
                (self.config.value_loss_coefficient * value_loss).backward()
                critic_norm = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(),
                    self.config.max_gradient_norm,
                )
                self.critic_optimizer.step()
                variance = explained_variance(
                    new_values.detach(),
                    batch.returns.to(self.device),
                )
                values = (
                    actor_loss,
                    value_loss,
                    entropy,
                    approx_kl,
                    variance,
                    actor_norm,
                    critic_norm,
                )
                for key, value in zip(totals, values, strict=True):
                    totals[key] += float(value.detach())
                updates += 1
        return {key: value / max(updates, 1) for key, value in totals.items()}

    def checkpoint(self) -> dict[str, Any]:
        """Return a round-trip-safe hierarchy checkpoint payload."""
        return {
            "hierarchy_schema_version": 1,
            "config": asdict(self.config),
            "high_level_actor_state_dict": self.actor.state_dict(),
            "high_level_critic_state_dict": self.critic.state_dict(),
            "high_level_actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "high_level_critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
        }

    def load_checkpoint(self, checkpoint: dict[str, Any], optimizers: bool = True) -> None:
        """Restore role and target policy state."""
        if checkpoint.get("hierarchy_schema_version") != 1:
            raise ValueError("unsupported hierarchy checkpoint schema")
        self.actor.load_state_dict(checkpoint["high_level_actor_state_dict"])
        self.critic.load_state_dict(checkpoint["high_level_critic_state_dict"])
        if optimizers:
            self.actor_optimizer.load_state_dict(
                checkpoint["high_level_actor_optimizer_state_dict"]
            )
            self.critic_optimizer.load_state_dict(
                checkpoint["high_level_critic_optimizer_state_dict"]
            )
