"""Typed hierarchy actions and option-level samples."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class HighLevelActionBatch:
    """Factorized categorical target and role actions."""

    targets: Tensor
    roles: Tensor
    target_log_probs: Tensor
    role_log_probs: Tensor
    target_entropy: Tensor
    role_entropy: Tensor

    @property
    def log_probs(self) -> Tensor:
        """Return the factorized joint log probability."""
        return self.target_log_probs + self.role_log_probs

    @property
    def entropy(self) -> Tensor:
        """Return the sum of factor entropies."""
        return self.target_entropy + self.role_entropy


@dataclass(frozen=True)
class OptionBatch:
    """Flat active option transitions for hierarchical PPO."""

    observations: Tensor
    centralized_states: Tensor
    target_masks: Tensor
    role_masks: Tensor
    targets: Tensor
    roles: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    active_masks: Tensor


@dataclass(frozen=True)
class TargetOptionBatch:
    """Flat active samples for target-only categorical PPO."""

    observations: Tensor
    target_masks: Tensor
    previous_targets: Tensor
    assignment_age: Tensor
    targets: Tensor
    old_log_probs: Tensor
    old_values: Tensor
    advantages: Tensor
    returns: Tensor
    active_masks: Tensor
    provenance: Tensor
