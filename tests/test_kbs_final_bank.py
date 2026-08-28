"""Regression tests for the prospective final-bank and reporting helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.kbs.analyze_knowledge_validity import _rank
from scripts.kbs.final_bank_common import METHODS, TRAINING_SEEDS
from scripts.kbs.freeze_final_untouched_bank import FINAL_BANK_SIZE, FIRST_FINAL_SEED
from scripts.kbs.generate_final_completion_artifacts import _seed_metric_means
from scripts.kbs.plot_final_qualitative import load_frozen_traces


def test_final_bank_defines_only_the_five_frozen_claim_methods() -> None:
    assert tuple(METHODS) == (
        "nearest_k1",
        "original_k2",
        "random_k1",
        "shared_k1",
        "reachability_k1",
    )
    paths = {METHODS[method].checkpoint(seed) for method in METHODS for seed in TRAINING_SEEDS}
    assert len(paths) == 25


def test_prospective_seed_range_is_unique_and_disjoint_from_historical_ranges() -> None:
    seeds = list(range(FIRST_FINAL_SEED, FIRST_FINAL_SEED + FINAL_BANK_SIZE))
    assert len(seeds) == len(set(seeds)) == 500
    assert min(seeds) > 1_000_000


def test_seed_metric_means_uses_training_seed_as_replicate() -> None:
    rows = [
        {
            "training_seed": str(training_seed),
            "interception_rate": str(value),
            "perfect_defense": "True",
        }
        for training_seed in TRAINING_SEEDS
        for value in (training_seed / 10, training_seed / 10 + 0.2)
    ]
    means = _seed_metric_means(rows)
    assert np.allclose(means["interception_rate"], [0.1, 0.2, 0.3, 0.4, 0.5])


def test_seed_metric_means_filters_multi_policy_reference_artifact() -> None:
    rows = [
        {
            "policy": f"{policy}_seed{training_seed}",
            "training_seed": str(training_seed),
            "interception_rate": str(value),
        }
        for policy, value in (("k1", 0.9), ("k2", 0.1))
        for training_seed in TRAINING_SEEDS
    ]
    means = _seed_metric_means(rows, policy_prefix="k1_seed")
    assert means["interception_rate"] == [0.9] * 5


def test_threat_rank_respects_direction_and_validity() -> None:
    values = np.asarray([0.5, 0.1, 0.9, 0.0])
    valid = np.asarray([True, True, True, False])
    assert _rank(1, values, valid, descending=False) == 1
    assert _rank(2, values, valid, descending=True) == 1
    assert _rank(3, values, valid, descending=False) == 0


def test_figure5_traces_remain_exact_seed_6250_seed0_evidence() -> None:
    try:
        traces = load_frozen_traces()
    except FileNotFoundError:
        pytest.skip("generated qualitative traces are not included in a code-only clone")
    assert {payload["scenario_seed"] for payload in traces.values()} == {6250}
    assert {int(payload["metrics"]["interceptions"]) for payload in traces.values()} == {10, 12}
