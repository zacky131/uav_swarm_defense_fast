"""Stage 4C pairwise, Sinkhorn, projection, and repair regression tests."""

from __future__ import annotations

import pytest
import torch

from uav_swarm_defense.allocation.matching_dataset import canonical_dataset_digest
from uav_swarm_defense.allocation.pairwise_score import PairwiseScoreNetwork
from uav_swarm_defense.allocation.projection import allocation_mask, hard_project
from uav_swarm_defense.allocation.reassignment import partial_repair
from uav_swarm_defense.allocation.schema import (
    ObservableAllocationState,
    ObservableDefenderSet,
    ObservableThreatSet,
)
from uav_swarm_defense.allocation.sinkhorn import (
    masked_sinkhorn,
    temperature_at_step,
)


def _state(defenders: int, threats: int, active: int | None = None) -> ObservableAllocationState:
    generator = torch.Generator().manual_seed(77 + defenders + threats)
    active_count = defenders if active is None else active
    defender_mask = torch.arange(defenders) < active_count
    threat_mask = torch.ones(threats, dtype=torch.bool)
    source = defender_mask[None, :].expand(threats, -1).clone()
    return ObservableAllocationState(
        ObservableDefenderSet(
            torch.randn(defenders, 20, generator=generator),
            defender_mask,
            defender_mask.clone(),
        ),
        ObservableThreatSet(
            torch.randn(threats, 8, generator=generator),
            threat_mask,
            source,
            torch.ones(threats),
            torch.zeros(threats),
        ),
        torch.full((defenders,), -1, dtype=torch.long),
        torch.zeros(defenders),
    )


def test_pairwise_score_is_target_permutation_equivariant() -> None:
    torch.manual_seed(3)
    model = PairwiseScoreNetwork()
    state = _state(4, 12)
    permutation = torch.randperm(12)
    permuted = ObservableAllocationState(
        state.defenders,
        ObservableThreatSet(
            state.threats.features[permutation],
            state.threats.valid_mask[permutation],
            state.threats.source_mask[permutation],
            state.threats.confidence[permutation],
            state.threats.age[permutation],
        ),
        state.previous_assignment,
        state.assignment_age,
    )
    assert torch.allclose(
        model(state)[:, :12][:, permutation],
        model(permuted)[:, :12],
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("defenders", "threats", "active"),
    [(3, 8, 3), (4, 12, 4), (8, 3, 8), (4, 0, 4), (4, 12, 1), (8, 40, 6)],
)
@pytest.mark.parametrize("log_domain", [False, True])
def test_rectangular_masked_sinkhorn(
    defenders: int,
    threats: int,
    active: int,
    log_domain: bool,
) -> None:
    state = _state(defenders, threats, active)
    mask = allocation_mask(state)
    scores = torch.randn(mask.shape).masked_fill(~mask, -torch.inf)
    soft = masked_sinkhorn(
        scores,
        mask,
        threats,
        temperature=0.4,
        iterations=50,
        log_domain=log_domain,
    )
    assert torch.isfinite(soft).all()
    assert torch.count_nonzero(soft[~mask]) == 0
    assert torch.allclose(soft.sum(dim=-1), torch.ones(defenders), atol=2e-3)
    if threats:
        assert torch.all(soft[:, :threats].sum(dim=0) <= 1.0 + 2e-3)
    hard = hard_project(scores, mask, threats, soft_assignment=soft)
    real = hard.targets[hard.targets >= 0]
    assert torch.unique(real).numel() == real.numel()
    assert hard.duplicate_soft_preferences >= 0
    assert 0.0 <= hard.soft_hard_disagreement <= 1.0


def test_all_invalid_targets_use_private_dummies() -> None:
    state = _state(4, 12)
    state.threats.valid_mask.fill_(False)
    mask = allocation_mask(state)
    soft = masked_sinkhorn(torch.zeros_like(mask, dtype=torch.float32), mask, 12)
    assert torch.equal(soft.argmax(dim=-1), torch.arange(4) + 12)


def test_partial_repair_preserves_unaffected_assignments() -> None:
    state = _state(4, 8)
    mask = allocation_mask(state)
    scores = torch.randn(mask.shape)
    previous = torch.tensor([0, 1, 2, 3])
    mask[1, 1] = False
    repaired = partial_repair(scores, mask, previous, 8)
    assert repaired.targets[0] == 0
    assert repaired.targets[2] == 2
    assert repaired.targets[3] == 3
    assert repaired.targets[1] != 1


def test_temperature_schedule_is_bounded_and_decreasing() -> None:
    assert temperature_at_step(0, 1.0, 0.2, 100) == 1.0
    assert temperature_at_step(50, 1.0, 0.2, 100) == pytest.approx(0.6)
    assert temperature_at_step(200, 1.0, 0.2, 100) == pytest.approx(0.2)


def test_matching_dataset_digest_is_deterministic_and_order_independent() -> None:
    first = {"b": torch.arange(4).numpy(), "a": torch.ones(2, 3).numpy()}
    second = {"a": first["a"].copy(), "b": first["b"].copy()}
    assert canonical_dataset_digest(first) == canonical_dataset_digest(second)
    second["b"][0] = 8
    assert canonical_dataset_digest(first) != canonical_dataset_digest(second)


@pytest.mark.parametrize(
    ("defenders", "threats"),
    [(3, 8), (4, 12), (5, 16), (6, 24), (8, 40)],
)
def test_pairwise_checkpoint_schema_is_capacity_invariant(
    defenders: int,
    threats: int,
) -> None:
    model = PairwiseScoreNetwork()
    restored = PairwiseScoreNetwork(
        **{
            "defender_dim": int(model.schema()["defender_dim"]),
            "threat_dim": int(model.schema()["threat_dim"]),
            "hidden_size": int(model.schema()["hidden_size"]),
        }
    )
    restored.load_state_dict(model.state_dict())
    scores = restored(_state(defenders, threats))
    assert scores.shape == (defenders, threats + defenders)
    assert "max_defenders" not in restored.schema()
    assert "max_attackers" not in restored.schema()
