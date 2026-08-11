"""Stage 4B target pointer and behavior-cloning regression tests."""

from __future__ import annotations

import torch

from uav_swarm_defense.hierarchy.behavior_cloning import (
    BehaviorCloningConfig,
    balanced_class_weights,
    behavior_clone_checkpoint,
    restore_behavior_clone,
)
from uav_swarm_defense.hierarchy.target_actor import TargetOnlyActor


def _observations(batch: int, defenders: int, attackers: int) -> torch.Tensor:
    width = 14 + defenders * 12 + defenders + attackers * 14 + attackers + 6
    values = torch.zeros(batch, width)
    attacker_mask_start = 14 + defenders * 12 + defenders + attackers * 14
    values[:, attacker_mask_start : attacker_mask_start + attackers] = 1.0
    attacker_start = 14 + defenders * 12 + defenders
    values[:, attacker_start : attacker_start + attackers * 14] = torch.randn(
        batch,
        attackers * 14,
    )
    return values


def test_behavior_clone_target_masks_are_strict() -> None:
    actor = TargetOnlyActor(4, 6)
    observations = _observations(3, 4, 6)
    masks = torch.zeros(3, 7, dtype=torch.bool)
    masks[:, 2] = True
    logits = actor(
        observations,
        masks,
        torch.full((3,), 6),
        torch.zeros(3),
    )
    assert torch.all(logits.argmax(dim=-1) == 2)
    assert torch.isneginf(logits[~masks]).all()


def test_pointer_target_score_changes_with_target_features() -> None:
    torch.manual_seed(9)
    actor = TargetOnlyActor(4, 3)
    observations = _observations(1, 4, 3)
    masks = torch.tensor([[True, True, True, False]])
    baseline = actor(observations, masks, torch.tensor([3]), torch.zeros(1))
    attacker_start = 14 + 4 * 12 + 4
    changed = observations.clone()
    changed[:, attacker_start + 14 : attacker_start + 28] += 2.0
    result = actor(changed, masks, torch.tensor([3]), torch.zeros(1))
    assert not torch.equal(baseline[:, 1], result[:, 1])


def test_target_actor_parameters_are_capacity_invariant() -> None:
    small = TargetOnlyActor(3, 8)
    large = TargetOnlyActor(8, 40)
    assert {key: tuple(value.shape) for key, value in small.state_dict().items()} == {
        key: tuple(value.shape) for key, value in large.state_dict().items()
    }
    logits = large(
        _observations(2, 8, 40),
        torch.ones(2, 41, dtype=torch.bool),
        torch.full((2,), 40),
        torch.zeros(2),
    )
    assert logits.shape == (2, 41)


def test_no_target_class_balancing_upweights_rare_class() -> None:
    weights = balanced_class_weights(torch.tensor([0, 0, 0, 0, 1]), 2)
    assert weights[1] > weights[0]
    assert torch.isfinite(weights).all()


def test_behavior_clone_checkpoint_round_trip(tmp_path) -> None:
    torch.manual_seed(3)
    actor = TargetOnlyActor(4, 6)
    path = tmp_path / "best.pt"
    torch.save(
        behavior_clone_checkpoint(
            actor,
            BehaviorCloningConfig(),
            3,
            "abc",
            {"top1_agreement": 0.5},
        ),
        path,
    )
    restored, payload = restore_behavior_clone(path, torch.device("cpu"))
    observations = _observations(2, 4, 6)
    masks = torch.ones(2, 7, dtype=torch.bool)
    previous = torch.tensor([0, 6])
    ages = torch.tensor([0.1, 0.3])
    assert torch.equal(
        actor(observations, masks, previous, ages),
        restored(observations, masks, previous, ages),
    )
    assert payload["dataset_content_sha256"] == "abc"
