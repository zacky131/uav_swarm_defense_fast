"""Explicit, disjoint experiment seed partitions."""

from __future__ import annotations

import json
from pathlib import Path


def load_seed_file(path: str | Path, minimum_count: int = 1) -> list[int]:
    """Load a unique integer seed list and require enough entries."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ValueError(f"seed file does not exist: {source}") from error
    if not isinstance(raw, list) or any(
        isinstance(seed, bool) or not isinstance(seed, int) for seed in raw
    ):
        raise ValueError(f"seed file must contain a JSON list of integers: {source}")
    seeds = [int(seed) for seed in raw]
    if len(seeds) < minimum_count:
        raise ValueError(
            f"seed file {source} contains {len(seeds)} seeds; at least {minimum_count} are required"
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seed file contains duplicate values: {source}")
    return seeds


def validate_seed_partitions(validation: list[int], final_test: list[int]) -> None:
    """Reject leakage between checkpoint-selection and final-test seeds."""
    overlap = sorted(set(validation) & set(final_test))
    if overlap:
        raise ValueError(f"validation and final-test seed sets overlap: {overlap}")
