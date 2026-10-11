"""Parameter-shared Independent PPO."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn

from uav_swarm_defense.algorithms.ppo_losses import (
    clipped_value_loss,
    explained_variance,
    masked_mean,
    policy_loss,
)
from uav_swarm_defense.buffers.rollout_buffer import RolloutBatch, RolloutBuffer
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.local_critic import LocalCritic


@dataclass
class UpdateMetrics:
    """Averaged diagnostics from one PPO update."""

    policy_loss: float = 0.0
    value_loss: float = 0.0
    entropy: float = 0.0
    approx_kl: float = 0.0
    old_approx_kl: float = 0.0
    clip_fraction: float = 0.0
    explained_variance: float = 0.0
    actor_gradient_norm: float = 0.0
    critic_gradient_norm: float = 0.0
    total_loss: float = 0.0
    actor_gradient_norm_squared: float = 0.0
    critic_gradient_norm_squared: float = 0.0
    actor_gradient_clip_hits: float = 0.0
    critic_gradient_clip_hits: float = 0.0
    updates: int = 0

    def averaged(self) -> dict[str, float]:
        """Return means as a serializable mapping."""
        count = max(self.updates, 1)
        values = asdict(self)
        values.pop("updates")
        averaged = {key: float(value / count) for key, value in values.items()}
        averaged["actor_gradient_norm_std"] = float(
            max(
                averaged["actor_gradient_norm_squared"]
                - averaged["actor_gradient_norm"] ** 2,
                0.0,
            )
            ** 0.5
        )
        averaged["critic_gradient_norm_std"] = float(
            max(
                averaged["critic_gradient_norm_squared"]
                - averaged["critic_gradient_norm"] ** 2,
                0.0,
            )
            ** 0.5
        )
        averaged["actor_gradient_clip_fraction"] = averaged.pop(
            "actor_gradient_clip_hits"
        )
        averaged["critic_gradient_clip_fraction"] = averaged.pop(
            "critic_gradient_clip_hits"
        )
        averaged.pop("actor_gradient_norm_squared")
        averaged.pop("critic_gradient_norm_squared")
        return averaged


class IPPO:
    """Shared actor and shared local critic with PPO updates."""

    algorithm = "ippo"

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        config: TrainingConfig,
        device: torch.device,
        environment_config: EnvironmentConfig | None = None,
    ) -> None:
        self.config = config
        self.device = device
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.actor: Any = build_actor(observation_dim, action_dim, config, environment_config).to(
            device
        )
        self.critic: nn.Module = LocalCritic(
            observation_dim,
            config.hidden_sizes,
            config.activation,
            config.orthogonal_initialization,
            config.critic_output_gain,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=config.actor_learning_rate,
            eps=config.adam_epsilon,
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=config.critic_learning_rate,
            eps=config.adam_epsilon,
        )

    def values(self, observations: Tensor, states: Tensor, ego_features: Tensor) -> Tensor:
        """Estimate local values; global inputs are intentionally ignored."""
        del states, ego_features
        shape = observations.shape[:-1]
        return self.critic(observations.reshape(-1, observations.shape[-1])).reshape(shape)

    def batch_values(self, batch: RolloutBatch) -> Tensor:
        """Evaluate one flat local-critic minibatch."""
        return self.critic(batch.observations.to(self.device))

    @torch.no_grad()
    def act(
        self,
        observations: Tensor,
        states: Tensor,
        ego_features: Tensor,
        active_masks: Tensor,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return masked actions, log probabilities, latent actions, and values."""
        shape = observations.shape[:-1]
        flat = observations.reshape(-1, observations.shape[-1]).to(self.device)
        if deterministic:
            actions = self.actor.deterministic(flat)
            log_probs, _entropy = self.actor.evaluate_actions(flat, actions)
            pre_tanh = torch.atanh(actions.clamp(-1 + 1e-6, 1 - 1e-6))
        else:
            actions, log_probs, _entropy, pre_tanh = self.actor.sample(flat)
        mask = active_masks.reshape(-1).to(self.device)
        actions = actions * mask[:, None]
        values = self.values(
            observations.to(self.device), states.to(self.device), ego_features.to(self.device)
        )
        return (
            actions.reshape(*shape, self.action_dim),
            log_probs.reshape(shape),
            pre_tanh.reshape(*shape, self.action_dim),
            values,
        )

    def _accumulate(
        self,
        metrics: UpdateMetrics,
        actor_loss: Tensor,
        value_loss: Tensor,
        entropy: Tensor,
        approx_kl: Tensor,
        old_approx_kl: Tensor,
        clip_fraction: Tensor,
        variance: Tensor,
        actor_norm: Tensor,
        critic_norm: Tensor,
        total_loss: Tensor,
    ) -> None:
        metrics.policy_loss += float(actor_loss.detach())
        metrics.value_loss += float(value_loss.detach())
        metrics.entropy += float(entropy.detach())
        metrics.approx_kl += float(approx_kl.detach())
        metrics.old_approx_kl += float(old_approx_kl.detach())
        metrics.clip_fraction += float(clip_fraction.detach())
        metrics.explained_variance += float(variance.detach())
        metrics.actor_gradient_norm += float(actor_norm)
        metrics.critic_gradient_norm += float(critic_norm)
        metrics.total_loss += float(total_loss.detach())
        metrics.actor_gradient_norm_squared += float(actor_norm) ** 2
        metrics.critic_gradient_norm_squared += float(critic_norm) ** 2
        metrics.actor_gradient_clip_hits += float(actor_norm > self.config.max_gradient_norm)
        metrics.critic_gradient_clip_hits += float(critic_norm > self.config.max_gradient_norm)
        metrics.updates += 1

    def update(self, buffer: RolloutBuffer, update_index: int) -> dict[str, float]:
        """Optimize actor and critic over deterministic shuffled minibatches."""
        metrics = UpdateMetrics()
        auxiliary_loss_total = 0.0
        auxiliary_updates = 0
        stop = False
        for epoch in range(self.config.update_epochs):
            batches = buffer.minibatches(
                self.config.num_minibatches,
                self.config.seed + update_index * 1009 + epoch,
            )
            for batch in batches:
                observations = batch.observations.to(self.device)
                pre_tanh_actions = batch.pre_tanh_actions.to(self.device)
                old_log_probs = batch.old_log_probs.to(self.device)
                advantages = batch.advantages.to(self.device)
                masks = batch.active_masks.to(self.device)
                new_log_probs = self.actor.evaluate_pre_tanh(observations, pre_tanh_actions)
                entropy_values = self.actor.current_policy_entropy(observations)
                actor_loss, approx_kl, old_approx_kl, clip_fraction = policy_loss(
                    new_log_probs,
                    old_log_probs,
                    advantages,
                    masks,
                    self.config.clip_coefficient,
                )
                entropy = masked_mean(entropy_values, masks)
                actor_objective = actor_loss - self.config.entropy_coefficient * entropy
                auxiliary_method = getattr(self.actor, "auxiliary_loss", None)
                auxiliary_loss = (
                    None
                    if auxiliary_method is None
                    else auxiliary_method(
                        observations,
                        batch.actions.to(self.device),
                        advantages,
                    )
                )
                if auxiliary_loss is None:
                    auxiliary_loss = torch.zeros((), device=self.device)
                else:
                    auxiliary_loss_total += float(auxiliary_loss.detach())
                    auxiliary_updates += 1
                actor_objective = (
                    actor_objective + self.config.casec_auxiliary_coefficient * auxiliary_loss
                )
                if not torch.isfinite(actor_objective):
                    raise FloatingPointError("non-finite actor loss")
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_objective.backward()
                actor_norm = torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.config.max_gradient_norm
                )
                self.actor_optimizer.step()

                new_values = self.batch_values(batch)
                old_values = batch.old_values.to(self.device)
                returns = batch.returns.to(self.device)
                critic_loss = clipped_value_loss(
                    new_values,
                    old_values,
                    returns,
                    masks,
                    self.config.value_clip_coefficient,
                )
                if not torch.isfinite(critic_loss):
                    raise FloatingPointError("non-finite critic loss")
                self.critic_optimizer.zero_grad(set_to_none=True)
                (self.config.value_loss_coefficient * critic_loss).backward()
                critic_norm = torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_gradient_norm
                )
                self.critic_optimizer.step()
                variance = explained_variance(new_values.detach(), returns)
                self._accumulate(
                    metrics,
                    actor_loss,
                    critic_loss,
                    entropy,
                    approx_kl,
                    old_approx_kl,
                    clip_fraction,
                    variance,
                    actor_norm,
                    critic_norm,
                    actor_objective
                    + self.config.value_loss_coefficient * critic_loss.detach(),
                )
                if self.config.target_kl is not None and approx_kl > self.config.target_kl:
                    stop = True
                    break
            if stop:
                break
        result = metrics.averaged()
        result.update(
            {
                "mean_log_std": float(self.actor.log_std.detach().mean()),
                "mean_action_std": float(self.actor.log_std.detach().exp().mean()),
                "learning_rate": self.actor_optimizer.param_groups[0]["lr"],
            }
        )
        if not self.config.extended_diagnostics:
            for name in (
                "total_loss",
                "actor_gradient_norm_std",
                "critic_gradient_norm_std",
                "actor_gradient_clip_fraction",
                "critic_gradient_clip_fraction",
                "mean_action_std",
            ):
                result.pop(name, None)
        if auxiliary_updates:
            mean_auxiliary_loss = auxiliary_loss_total / auxiliary_updates
            result["auxiliary_loss"] = mean_auxiliary_loss
            result["pairwise_proxy_prediction_error"] = mean_auxiliary_loss
        diagnostics = getattr(self.actor, "diagnostics", None)
        if diagnostics is not None:
            result.update(diagnostics())
        return result

    def state_dicts(self) -> dict[str, Any]:
        """Return network and optimizer states for checkpointing."""
        return {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
        }

    def load_state_dicts(self, checkpoint: dict[str, Any], optimizers: bool = True) -> None:
        """Restore network states and optionally optimizer states."""
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        if optimizers:
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
