"""Optional numerically stable running normalization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class RunningMeanStd:
    """Parallel-variance running statistics with serializable state."""

    def __init__(self, shape: tuple[int, ...], epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, np.float64)
        self.variance = np.ones(shape, np.float64)
        self.count = epsilon

    def update(self, values: NDArray[np.floating]) -> None:
        """Update from a leading-batch array."""
        values = np.asarray(values, dtype=np.float64)
        batch_mean = values.mean(axis=0)
        batch_variance = values.var(axis=0)
        batch_count = values.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        moment = self.variance * self.count + batch_variance * batch_count
        moment += delta**2 * self.count * batch_count / total
        self.variance = moment / total
        self.count = total

    def normalize(self, values: NDArray[np.floating]) -> NDArray[np.float32]:
        """Normalize and clip values."""
        normalized = (values - self.mean) / np.sqrt(self.variance + 1e-8)
        return np.clip(normalized, -10.0, 10.0).astype(np.float32)
