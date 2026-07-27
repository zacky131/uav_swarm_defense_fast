"""Cross-episode metric aggregation."""

from __future__ import annotations

from typing import Any

import numpy as np


def aggregate_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute finite mean and standard deviation for numeric episode metrics."""
    result: dict[str, Any] = {"episodes": len(episodes)}
    if not episodes:
        return result
    for key in sorted(set.intersection(*(set(item) for item in episodes))):
        values = [item[key] for item in episodes]
        if all(isinstance(value, (int, float, bool)) for value in values):
            data = np.asarray(values, dtype=float)
            result[f"{key}_mean"] = float(np.mean(data))
            result[f"{key}_std"] = float(np.std(data))
    return result
