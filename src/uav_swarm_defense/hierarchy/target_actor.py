"""Masked factorized target and role actor."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.hierarchy.schema import HighLevelActionBatch
from uav_swarm_defense.networks.entity_encoders import EntityEncoder
from uav_swarm_defense.networks.mlp import build_mlp


class TargetActor(nn.Module):
    """Score locally visible attacker slots plus an always-valid no-target option."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.ego_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.target_score = build_mlp(
            2 * embedding_dim,
            [embedding_dim],
            1,
            "tanh",
            0.01,
            True,
        )
        self.no_target_score = build_mlp(
            embedding_dim,
            [embedding_dim],
            1,
            "tanh",
            0.01,
            True,
        )

    def forward(
        self,
        observations: Tensor,
        target_masks: Tensor | None = None,
    ) -> Tensor:
        """Return finite valid logits and ``-inf`` for hidden attacker slots."""
        structured = structured_actor_batch_from_flat(
            observations,
            self.max_defenders,
            self.max_attackers,
        )
        visible = structured.attacker_mask.bool()
        if target_masks is not None:
            expected = (observations.shape[0], self.max_attackers + 1)
            if tuple(target_masks.shape) != expected:
                raise ValueError(f"target mask shape must be {expected}")
            visible = visible & target_masks[:, : self.max_attackers].bool()
        ego = self.ego_encoder(structured.ego_features)
        attackers = self.attacker_encoder(structured.attacker_features, visible)
        expanded_ego = ego[:, None, :].expand(-1, self.max_attackers, -1)
        attacker_logits = self.target_score(torch.cat((expanded_ego, attackers), dim=-1))
        attacker_logits = attacker_logits.squeeze(-1).masked_fill(~visible, -torch.inf)
        no_target = self.no_target_score(ego)
        if target_masks is not None and not torch.all(target_masks[:, -1].bool()):
            raise ValueError("no-target option must remain valid")
        return torch.cat((attacker_logits, no_target), dim=-1)


class TargetOnlyActor(nn.Module):
    """Capacity-compatible target pointer conditioned on assignment history."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        embedding_dim: int = 64,
        no_target_bias: float = -2.0,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.embedding_dim = embedding_dim
        self.no_target_bias = no_target_bias
        self.ego_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.attacker_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.target_score = build_mlp(
            2 * embedding_dim + 2,
            [embedding_dim],
            1,
            "tanh",
            0.01,
            True,
        )
        self.no_target_score = build_mlp(
            embedding_dim + 2,
            [embedding_dim],
            1,
            "tanh",
            0.01,
            True,
        )
        output = self.no_target_score[-1]
        if not isinstance(output, nn.Linear):
            raise TypeError("no-target score must end in a linear layer")
        nn.init.constant_(output.bias, no_target_bias)

    def forward(
        self,
        observations: Tensor,
        target_masks: Tensor,
        previous_targets: Tensor,
        assignment_age: Tensor,
    ) -> Tensor:
        """Score only actor-visible, externally valid target actions."""
        batch = observations.shape[0]
        expected = (batch, self.max_attackers + 1)
        if tuple(target_masks.shape) != expected:
            raise ValueError(f"target mask shape must be {expected}")
        if tuple(previous_targets.shape) != (batch,):
            raise ValueError("previous targets must have shape [batch]")
        if tuple(assignment_age.shape) != (batch,):
            raise ValueError("assignment age must have shape [batch]")
        masks = target_masks.bool()
        if not torch.all(masks.any(dim=-1)):
            raise ValueError("every target mask needs at least one valid action")
        structured = structured_actor_batch_from_flat(
            observations,
            self.max_defenders,
            self.max_attackers,
        )
        visible = structured.attacker_mask.bool() & masks[:, :-1]
        ego = self.ego_encoder(structured.ego_features)
        attackers = self.attacker_encoder(structured.attacker_features, visible)
        previous_indicator = (
            torch.arange(self.max_attackers, device=observations.device)[None, :]
            == previous_targets[:, None]
        ).to(observations.dtype)
        ages = assignment_age[:, None].expand(-1, self.max_attackers)
        attacker_features = torch.cat(
            (
                ego[:, None, :].expand(-1, self.max_attackers, -1),
                attackers,
                previous_indicator[..., None],
                ages[..., None],
            ),
            dim=-1,
        )
        attacker_logits = self.target_score(attacker_features).squeeze(-1)
        attacker_logits = attacker_logits.masked_fill(~visible, -torch.inf)
        previous_none = (previous_targets == self.max_attackers).to(observations.dtype)
        no_target_features = torch.cat(
            (ego, previous_none[:, None], assignment_age[:, None]),
            dim=-1,
        )
        no_target = self.no_target_score(no_target_features).squeeze(-1)
        no_target = no_target.masked_fill(~masks[:, -1], -torch.inf)
        return torch.cat((attacker_logits, no_target[:, None]), dim=-1)

    def distribution(
        self,
        observations: Tensor,
        target_masks: Tensor,
        previous_targets: Tensor,
        assignment_age: Tensor,
    ) -> Categorical:
        """Construct the masked categorical target distribution."""
        return Categorical(
            logits=self(
                observations,
                target_masks,
                previous_targets,
                assignment_age,
            )
        )

    def act(
        self,
        observations: Tensor,
        target_masks: Tensor,
        previous_targets: Tensor,
        assignment_age: Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Select target actions and return log probabilities and entropy."""
        distribution = self.distribution(
            observations,
            target_masks,
            previous_targets,
            assignment_age,
        )
        targets = distribution.logits.argmax(dim=-1) if deterministic else distribution.sample()
        return (
            targets,
            distribution.log_prob(targets),
            distribution.entropy(),
        )

    def evaluate(
        self,
        observations: Tensor,
        target_masks: Tensor,
        previous_targets: Tensor,
        assignment_age: Tensor,
        targets: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate stored categorical actions for imitation or PPO."""
        distribution = self.distribution(
            observations,
            target_masks,
            previous_targets,
            assignment_age,
        )
        return distribution.log_prob(targets), distribution.entropy()


class RoleActor(nn.Module):
    """Condition explicit role logits on ego state and selected local target."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        role_count: int = 4,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.role_count = role_count
        self.ego_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.target_encoder = EntityEncoder(14, embedding_dim, "tanh", True)
        self.role_head = build_mlp(
            2 * embedding_dim,
            [embedding_dim],
            role_count,
            "tanh",
            0.01,
            True,
        )

    def forward(
        self,
        observations: Tensor,
        targets: Tensor,
        role_masks: Tensor | None = None,
    ) -> Tensor:
        """Return role logits conditioned only on actor-visible target features."""
        structured = structured_actor_batch_from_flat(
            observations,
            self.max_defenders,
            self.max_attackers,
        )
        if tuple(targets.shape) != (observations.shape[0],):
            raise ValueError("targets must have shape [batch]")
        safe_targets = targets.clamp(0, self.max_attackers - 1)
        row = torch.arange(observations.shape[0], device=observations.device)
        chosen = structured.attacker_features[row, safe_targets]
        selected_visible = (targets < self.max_attackers) & structured.attacker_mask[
            row, safe_targets
        ].bool()
        chosen = torch.where(
            selected_visible[:, None],
            chosen,
            torch.zeros_like(chosen),
        )
        features = torch.cat(
            (
                self.ego_encoder(structured.ego_features),
                self.target_encoder(chosen),
            ),
            dim=-1,
        )
        logits = self.role_head(features)
        if role_masks is not None:
            if tuple(role_masks.shape) != tuple(logits.shape):
                raise ValueError("role masks must match role logits")
            if not torch.all(role_masks.bool().any(dim=-1)):
                raise ValueError("every active role mask needs one valid action")
            logits = logits.masked_fill(~role_masks.bool(), -torch.inf)
        return logits


class HierarchicalActor(nn.Module):
    """Factorized categorical target and role policy."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        role_count: int = 4,
        embedding_dim: int = 64,
    ) -> None:
        super().__init__()
        self.target_actor = TargetActor(max_defenders, max_attackers, embedding_dim)
        self.role_actor = RoleActor(
            max_defenders,
            max_attackers,
            role_count,
            embedding_dim,
        )

    def act(
        self,
        observations: Tensor,
        target_masks: Tensor,
        role_masks: Tensor,
        *,
        deterministic: bool = False,
    ) -> HighLevelActionBatch:
        """Sample or greedily select factorized categorical actions."""
        target_distribution = Categorical(logits=self.target_actor(observations, target_masks))
        targets = (
            target_distribution.logits.argmax(dim=-1)
            if deterministic
            else target_distribution.sample()
        )
        role_distribution = Categorical(logits=self.role_actor(observations, targets, role_masks))
        roles = (
            role_distribution.logits.argmax(dim=-1) if deterministic else role_distribution.sample()
        )
        return HighLevelActionBatch(
            targets,
            roles,
            target_distribution.log_prob(targets),
            role_distribution.log_prob(roles),
            target_distribution.entropy(),
            role_distribution.entropy(),
        )

    def evaluate(
        self,
        observations: Tensor,
        target_masks: Tensor,
        role_masks: Tensor,
        targets: Tensor,
        roles: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Evaluate stored factorized actions for PPO."""
        target_distribution = Categorical(logits=self.target_actor(observations, target_masks))
        role_distribution = Categorical(logits=self.role_actor(observations, targets, role_masks))
        log_probs = target_distribution.log_prob(targets) + role_distribution.log_prob(roles)
        entropy = target_distribution.entropy() + role_distribution.entropy()
        return log_probs, entropy
