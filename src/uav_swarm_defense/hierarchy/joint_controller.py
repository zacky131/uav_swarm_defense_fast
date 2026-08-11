"""Joint fine-tuning safeguards for the target-conditioned motion policy."""

from __future__ import annotations

import copy

import torch
from torch import Tensor

from uav_swarm_defense.hierarchy.assignment_context import AssignmentContext
from uav_swarm_defense.hierarchy.target_conditioning import (
    TargetConditionedMotionPolicy,
    TargetRelationMotionPolicy,
)

MotionPolicy = TargetConditionedMotionPolicy | TargetRelationMotionPolicy


def low_level_learning_rate(
    high_level_learning_rate: float,
    ratio: float,
) -> float:
    """Validate and compute the separate low-level learning rate."""
    if high_level_learning_rate <= 0.0:
        raise ValueError("high-level learning rate must be positive")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("low-level learning-rate ratio must lie within (0, 1]")
    return high_level_learning_rate * ratio


class ComplianceRetention:
    """Frozen reference used to detect target-compliance forgetting."""

    def __init__(self, policy: MotionPolicy) -> None:
        self.reference = copy.deepcopy(policy).eval()
        for parameter in self.reference.parameters():
            parameter.requires_grad_(False)

    def loss(
        self,
        policy: MotionPolicy,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        """Penalize motion drift from the frozen compliant controller."""
        with torch.no_grad():
            reference = self.reference(observations, context, base_actions)
        return policy.compliance_retention_loss(
            observations,
            context,
            base_actions,
            reference,
        )
