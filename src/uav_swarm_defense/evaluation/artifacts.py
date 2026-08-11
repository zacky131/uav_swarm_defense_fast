"""Strict completeness checks for resumable evaluation artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def completed_evaluation_output(
    directory: str | Path,
    expected_seeds: list[int],
    expected_metadata: dict[str, Any],
) -> bool:
    """Return whether one output is complete and matches its declared protocol."""
    target = Path(directory)
    required = (
        target / "episode_metrics.csv",
        target / "aggregate_metrics.json",
        target / "journal_metadata.json",
        target / "resolved_environment_config.json",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        metadata = json.loads(required[2].read_text(encoding="utf-8"))
        aggregate = json.loads(required[1].read_text(encoding="utf-8"))
        json.loads(required[3].read_text(encoding="utf-8"))
        with required[0].open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        episode_seeds = [int(row["episode_seed"]) for row in rows]
    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False
    if any(metadata.get(key) != value for key, value in expected_metadata.items()):
        return False
    if episode_seeds != expected_seeds or len(set(episode_seeds)) != len(expected_seeds):
        return False
    try:
        episodes = int(aggregate["episodes"])
    except (KeyError, TypeError, ValueError):
        return False
    return episodes == len(expected_seeds)
