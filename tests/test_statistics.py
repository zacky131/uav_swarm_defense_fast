"""Hierarchical and paired statistical summaries."""

import pytest

from uav_swarm_defense.evaluation.statistics import (
    descriptive_statistics,
    hierarchical_policy_summary,
    paired_statistics,
)


def test_descriptive_and_paired_statistics() -> None:
    summary = descriptive_statistics([1.0, 2.0, 3.0], resamples=200)
    assert summary["mean"] == 2.0
    assert summary["median"] == 2.0
    assert summary["interquartile_range"] == 1.0
    paired = paired_statistics([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], resamples=200)
    assert paired["difference_mean"] == 1.0
    assert paired["difference_ci95_lower"] == 1.0
    assert paired["difference_ci95_upper"] == 1.0


def test_hierarchical_statistics_aggregate_episodes_within_seed() -> None:
    rows = [
        {"policy": "a", "training_seed": 0, "score": 0.0},
        {"policy": "a", "training_seed": 0, "score": 1.0},
        {"policy": "a", "training_seed": 1, "score": 1.0},
        {"policy": "a", "training_seed": 1, "score": 2.0},
    ]
    summary = hierarchical_policy_summary(rows, "score", resamples=200)
    assert summary["a"]["training_seed_means"] == {0: 0.5, 1: 1.5}
    assert summary["a"]["across_training_seeds"]["mean"] == 1.0


def test_paired_statistics_reject_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="equal shapes"):
        paired_statistics([1.0], [1.0, 2.0])
