"""Reproducible descriptive, paired, bootstrap, and hierarchical statistics."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _finite(values: Iterable[float]) -> NDArray[np.float64]:
    array = np.asarray(list(values), dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("statistics require a non-empty one-dimensional sample")
    if not np.isfinite(array).all():
        raise ValueError("statistics require finite values")
    return array


def bootstrap_confidence_interval(
    values: Iterable[float],
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for the mean."""
    sample = _finite(values)
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    if sample.size == 1:
        value = float(sample[0])
        return value, value
    rng = np.random.default_rng(seed)
    indexes = rng.integers(0, sample.size, size=(resamples, sample.size))
    bootstrapped = sample[indexes].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(bootstrapped, [alpha, 1.0 - alpha])
    return float(lower), float(upper)


def descriptive_statistics(
    values: Iterable[float], resamples: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Compute finite distribution summaries and a bootstrap mean interval."""
    sample = _finite(values)
    q1, median, q3 = np.quantile(sample, [0.25, 0.5, 0.75])
    lower, upper = bootstrap_confidence_interval(sample, resamples=resamples, seed=seed)
    return {
        "count": float(sample.size),
        "mean": float(sample.mean()),
        "standard_deviation": float(sample.std(ddof=1)) if sample.size > 1 else 0.0,
        "median": float(median),
        "interquartile_range": float(q3 - q1),
        "ci95_lower": lower,
        "ci95_upper": upper,
    }


def paired_statistics(
    reference: Iterable[float],
    comparison: Iterable[float],
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, float]:
    """Summarize paired ``comparison - reference`` effects."""
    first = _finite(reference)
    second = _finite(comparison)
    if first.shape != second.shape:
        raise ValueError("paired samples must have equal shapes")
    differences = second - first
    result = {
        f"difference_{key}": value
        for key, value in descriptive_statistics(
            differences, resamples=resamples, seed=seed
        ).items()
    }
    standard_deviation = differences.std(ddof=1) if differences.size > 1 else 0.0
    result["paired_effect_size_dz"] = (
        float(differences.mean() / standard_deviation) if standard_deviation > 0 else 0.0
    )
    return result


def hierarchical_policy_summary(
    rows: Iterable[dict[str, Any]],
    metric: str,
    policy_key: str = "policy",
    training_seed_key: str = "training_seed",
    resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Aggregate episodes within each training seed, then summarize across seeds."""
    grouped: dict[str, dict[int, list[float]]] = {}
    for row in rows:
        policy = str(row[policy_key])
        training_seed = int(row[training_seed_key])
        grouped.setdefault(policy, {}).setdefault(training_seed, []).append(float(row[metric]))
    summaries: dict[str, dict[str, Any]] = {}
    for policy, by_seed in sorted(grouped.items()):
        seed_means = {
            training_seed: float(np.mean(values))
            for training_seed, values in sorted(by_seed.items())
        }
        summaries[policy] = {
            "training_seed_means": seed_means,
            "across_training_seeds": descriptive_statistics(
                seed_means.values(), resamples=resamples, seed=seed
            ),
        }
    return summaries
