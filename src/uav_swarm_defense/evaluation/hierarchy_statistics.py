"""Deterministic descriptive statistics for paired hierarchy evaluations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class DescriptiveStatistics:
    """Compact distribution summary with a percentile bootstrap interval."""

    count: int
    mean: float
    standard_deviation: float
    median: float
    first_quartile: float
    third_quartile: float
    interquartile_range: float
    bootstrap_ci95_low: float
    bootstrap_ci95_high: float

    def to_dict(self) -> dict[str, float | int]:
        """Return JSON-compatible fields."""
        return {
            "count": self.count,
            "mean": self.mean,
            "standard_deviation": self.standard_deviation,
            "median": self.median,
            "first_quartile": self.first_quartile,
            "third_quartile": self.third_quartile,
            "interquartile_range": self.interquartile_range,
            "bootstrap_ci95_low": self.bootstrap_ci95_low,
            "bootstrap_ci95_high": self.bootstrap_ci95_high,
        }


def descriptive_statistics(
    values: NDArray[np.floating],
    *,
    bootstrap_samples: int = 10_000,
    seed: int = 44,
) -> DescriptiveStatistics:
    """Summarize finite scalar replicates with a reproducible mean CI."""
    data = np.asarray(values, np.float64)
    if data.ndim != 1 or not data.size or not np.isfinite(data).all():
        raise ValueError("statistics require a nonempty finite vector")
    rng = np.random.default_rng(seed)
    indexes = rng.integers(
        0,
        data.size,
        size=(bootstrap_samples, data.size),
    )
    bootstrap_means = data[indexes].mean(axis=1)
    first, median, third = np.quantile(data, [0.25, 0.5, 0.75])
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return DescriptiveStatistics(
        count=int(data.size),
        mean=float(data.mean()),
        standard_deviation=float(data.std(ddof=1)) if data.size > 1 else 0.0,
        median=float(median),
        first_quartile=float(first),
        third_quartile=float(third),
        interquartile_range=float(third - first),
        bootstrap_ci95_low=float(low),
        bootstrap_ci95_high=float(high),
    )


def paired_differences(
    baseline: NDArray[np.floating],
    candidate: NDArray[np.floating],
) -> NDArray[np.float64]:
    """Return candidate-minus-baseline effects with strict pairing."""
    left = np.asarray(baseline, np.float64)
    right = np.asarray(candidate, np.float64)
    if left.shape != right.shape:
        raise ValueError("paired statistics require identical shapes")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("paired statistics require finite values")
    return right - left
