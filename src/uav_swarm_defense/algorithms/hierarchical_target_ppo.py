"""Target-only option PPO initialized from behavior cloning."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch

from uav_swarm_defense.algorithms.ppo_losses import (
    clipped_value_loss,
    explained_variance,
    masked_mean,
    policy_loss,
)
from uav_swarm_defense.hierarchy.option_buffer import TargetOptionRolloutBuffer
from uav_swarm_defense.hierarchy.target_actor import TargetOnlyActor
from uav_swarm_defense.hierarchy.target_critic import TargetValueCritic


@dataclass(frozen=True)
class TargetPPOConfig:
    """Option-level target PPO hyperparameters."""

    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 3e-4
    clip_coefficient: float = 0.2
    value_clip_coefficient: float = 0.2
    entropy_coefficient: float = 0.01
    value_loss_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 4
    embedding_dim: int = 64
    no_target_bias: float = -2.0
    seed: int = 0


class HierarchicalTargetPPO:
    """Categorical target actor and local option-value critic."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        config: TargetPPOConfig,
        device: torch.device,
    ) -> None:
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.config = config
        self.device = device
        self.actor = TargetOnlyActor(
            max_defenders,
            max_attackers,
            config.embedding_dim,
            config.no_target_bias,
        ).to(device)
        self.critic = TargetValueCritic(
            max_defenders,
            max_attackers,
            config.embedding_dim,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.actor_learning_rate,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate,
        )

    def update(
        self,
        buffer: TargetOptionRolloutBuffer,
        update_index: int,
        entropy_coefficient: float | None = None,
    ) -> dict[str, float]:
        """Run masked categorical PPO over policy-provenance samples."""
        entropy_weight = (
            self.config.entropy_coefficient if entropy_coefficient is None else entropy_coefficient
        )
        if entropy_weight < 0.0:
            raise ValueError("entropy coefficient cannot be negative")
        totals = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "categorical_entropy": 0.0,
            "target_policy_kl": 0.0,
            "clip_fraction": 0.0,
            "explained_variance": 0.0,
            "actor_gradient_norm": 0.0,
            "critic_gradient_norm": 0.0,
        }
        updates = 0
        for epoch in range(self.config.update_epochs):
            batches = buffer.minibatches(
                self.config.num_minibatches,
                self.config.seed + update_index * 1009 + epoch,
            )
            for batch in batches:
                observations = batch.observations.to(self.device)
                masks = batch.active_masks.to(self.device)
                new_log_probs, entropy_values = self.actor.evaluate(
                    observations,
                    batch.target_masks.to(self.device),
                    batch.previous_targets.to(self.device),
                    batch.assignment_age.to(self.device),
                    batch.targets.to(self.device),
                )
                actor_loss, approximate_kl, _, clip_fraction = policy_loss(
                    new_log_probs,
                    batch.old_log_probs.to(self.device),
                    batch.advantages.to(self.device),
                    masks,
                    self.config.clip_coefficient,
                )
                entropy = masked_mean(entropy_values, masks)
                actor_objective = actor_loss - entropy_weight * entropy
                if not torch.isfinite(actor_objective):
                    raise FloatingPointError("non-finite target PPO actor loss")
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_objective.backward()
                actor_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(),
                    self.config.max_gradient_norm,
                )
                self.actor_optimizer.step()

                new_values = self.critic(
                    observations,
                    batch.previous_targets.to(self.device),
                    batch.assignment_age.to(self.device),
                )
                value_loss = clipped_value_loss(
                    new_values,
                    batch.old_values.to(self.device),
                    batch.returns.to(self.device),
                    masks,
                    self.config.value_clip_coefficient,
                )
                if not torch.isfinite(value_loss):
                    raise FloatingPointError("non-finite target PPO value loss")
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
                    approximate_kl,
                    clip_fraction,
                    variance,
                    actor_norm,
                    critic_norm,
                )
                for key, value in zip(totals, values, strict=True):
                    totals[key] += float(value.detach())
                updates += 1
        return {key: value / max(updates, 1) for key, value in totals.items()}

    def checkpoint(
        self,
        *,
        low_level_checkpoint: str,
        target_initialization: str,
        training_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        """Return a provenance-complete target-only PPO checkpoint."""
        return {
            "stage4b_target_ppo_schema_version": 1,
            "max_defenders": self.max_defenders,
            "max_attackers": self.max_attackers,
            "config": asdict(self.config),
            "low_level_checkpoint": low_level_checkpoint,
            "target_initialization": target_initialization,
            "training_metrics": training_metrics,
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
        }

    def load_checkpoint(
        self,
        payload: dict[str, Any],
        *,
        optimizers: bool = True,
    ) -> None:
        """Strictly restore target-only weights and optional optimizers."""
        if payload.get("stage4b_target_ppo_schema_version") != 1:
            raise ValueError("unsupported Stage4B target PPO checkpoint")
        self.actor.load_state_dict(payload["actor_state_dict"])
        self.critic.load_state_dict(payload["critic_state_dict"])
        if optimizers:
            self.actor_optimizer.load_state_dict(payload["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(payload["critic_optimizer_state_dict"])
