"""Target-only option PPO, curriculum, metrics, and joint safeguards."""

from __future__ import annotations

import numpy as np
import torch
from torch.distributions import Categorical

from uav_swarm_defense.algorithms.hierarchical_target_ppo import (
    HierarchicalTargetPPO,
    TargetPPOConfig,
)
from uav_swarm_defense.algorithms.ppo_losses import policy_loss
from uav_swarm_defense.hierarchy.assignment_context import (
    build_assignment_context,
)
from uav_swarm_defense.hierarchy.compliance_metrics import (
    duplicate_assignment_count,
    invalid_assignment_count,
    urgent_unassigned_count,
)
from uav_swarm_defense.hierarchy.joint_controller import (
    ComplianceRetention,
    low_level_learning_rate,
)
from uav_swarm_defense.hierarchy.option_buffer import TargetOptionRolloutBuffer
from uav_swarm_defense.hierarchy.target_conditioning import (
    TargetConditionedMotionPolicy,
)
from uav_swarm_defense.hierarchy.teacher_mixing import (
    enforce_minimum_dwell,
    mix_teacher_targets,
    target_curriculum_masks,
)


def _observations(batch: int, defenders: int = 2, attackers: int = 3) -> torch.Tensor:
    width = 14 + defenders * 12 + defenders + attackers * 14 + attackers + 6
    values = torch.zeros(batch, width)
    values[:, 8] = 1.0
    attacker_mask_start = 14 + defenders * 12 + defenders + attackers * 14
    values[:, attacker_mask_start : attacker_mask_start + attackers] = 1.0
    return values


def test_target_curriculum_and_teacher_mixing_provenance() -> None:
    visible = np.asarray([[True, False], [False, False]])
    active = np.asarray([True, False])
    masks = target_curriculum_masks(
        visible,
        active,
        allow_no_target_with_visible=False,
    )
    assert masks.tolist() == [[True, False, False], [False, False, True]]
    selected, provenance = mix_teacher_targets(
        np.asarray([0, 2]),
        np.asarray([1, 2]),
        1.0,
        np.random.default_rng(1),
        active,
    )
    assert selected.tolist() == [1, 2]
    assert provenance.tolist() == [1, 0]


def test_minimum_dwell_and_invalid_assignment_handling() -> None:
    masks = np.asarray([[True, True, False], [False, True, False]])
    selected, dwell = enforce_minimum_dwell(
        np.asarray([1, 99]),
        np.asarray([0, 0]),
        np.asarray([2, 20]),
        masks,
        minimum_dwell_steps=10,
    )
    assert selected.tolist() == [0, 1]
    assert dwell.tolist() == [2, 0]
    assert (
        invalid_assignment_count(
            np.asarray([2, 1]),
            masks,
            np.asarray([True, True]),
        )
        == 1
    )


def test_duplicate_and_urgent_unassigned_metrics() -> None:
    targets = np.asarray([0, 0, 3])
    active = np.asarray([True, True, True])
    assert duplicate_assignment_count(targets, active, 3) == 1
    assert (
        urgent_unassigned_count(
            targets,
            np.asarray([True, True, False]),
            active,
            3,
        )
        == 1
    )


def test_categorical_ppo_ratio_uses_stored_log_probability() -> None:
    old = Categorical(logits=torch.tensor([[0.0, 0.0]])).log_prob(torch.tensor([0]))
    new = Categorical(logits=torch.tensor([[1.0, 0.0]])).log_prob(torch.tensor([0]))
    loss, _, _, clipped = policy_loss(
        new,
        old,
        torch.ones(1),
        torch.ones(1),
        0.2,
    )
    expected_ratio = torch.exp(new - old)
    assert torch.allclose(loss, -expected_ratio.clamp(max=1.2))
    assert clipped.item() == 1.0


def test_target_option_buffer_masks_inactive_and_teacher_samples() -> None:
    observations = _observations(3)
    buffer = TargetOptionRolloutBuffer(1, 3, observations.shape[-1], 4)
    masks = torch.ones(3, 4, dtype=torch.bool)
    targets = torch.tensor([0, 1, 2])
    buffer.add(
        observations,
        masks,
        torch.full((3,), 3),
        torch.zeros(3),
        targets,
        torch.zeros(3),
        torch.zeros(3),
        torch.ones(3),
        torch.zeros(3),
        torch.zeros(3),
        torch.ones(3),
        torch.tensor([1.0, 0.0, 1.0]),
        torch.tensor([0, 0, 1], dtype=torch.int8),
    )
    buffer.finish(torch.zeros(3), 0.99, 0.95, False)
    batches = buffer.minibatches(1, 0)
    assert sum(batch.targets.numel() for batch in batches) == 1
    assert batches[0].targets.item() == 0


def test_target_ppo_checkpoint_round_trip() -> None:
    config = TargetPPOConfig(seed=2)
    source = HierarchicalTargetPPO(2, 3, config, torch.device("cpu"))
    payload = source.checkpoint(
        low_level_checkpoint="low.pt",
        target_initialization="bc.pt",
        training_metrics={},
    )
    restored = HierarchicalTargetPPO(2, 3, config, torch.device("cpu"))
    restored.load_checkpoint(payload)
    for expected, actual in zip(
        source.actor.parameters(),
        restored.actor.parameters(),
        strict=True,
    ):
        assert torch.equal(expected, actual)


def test_joint_lr_ratio_and_compliance_retention() -> None:
    assert low_level_learning_rate(1e-4, 0.1) == 1e-5
    policy = TargetConditionedMotionPolicy()
    retention = ComplianceRetention(policy)
    observations = _observations(2)
    context = build_assignment_context(
        observations,
        torch.tensor([0, 1]),
        2,
        3,
    )
    base = torch.zeros(2, 2)
    assert retention.loss(policy, observations, context, base).item() == 0.0
    with torch.no_grad():
        list(policy.parameters())[-1].add_(0.1)
    assert retention.loss(policy, observations, context, base).item() > 0.0
