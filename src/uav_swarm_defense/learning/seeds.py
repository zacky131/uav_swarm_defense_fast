"""Explicit, disjoint experiment seed partitions."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

Stage4PartitionRole = Literal[
    "development",
    "validation",
    "confirmation_test",
    "safety_test",
    "sealed_test",
    "ood_test",
]
JournalPartitionRole = Literal["development", "validation", "test", "ood"]

_STAGE4_PARTITIONS: dict[str, Stage4PartitionRole] = {
    "stage4_development_seeds.json": "development",
    "stage4_validation_seeds.json": "validation",
    "stage4_confirmation_test_seeds.json": "confirmation_test",
    "stage4_safety_test_seeds.json": "safety_test",
    "stage4_ood_test_seeds.json": "ood_test",
    "stage4b_development_seeds.json": "development",
    "stage4b_validation_seeds.json": "validation",
    "stage4b_sealed_test_seeds.json": "sealed_test",
    "stage4b_ood_seeds.json": "ood_test",
    "stage4c_development_seeds.json": "development",
    "stage4c_validation_seeds.json": "validation",
    "stage4c_sealed_test_seeds.json": "sealed_test",
    "stage4c_ood_seeds.json": "ood_test",
}

_JOURNAL_PARTITIONS: dict[str, JournalPartitionRole] = {
    "journal_dev_seeds.json": "development",
    "journal_validation_seeds.json": "validation",
    "journal_test_seeds.json": "test",
    "journal_ood_seeds.json": "ood",
}


def journal_partition_role(path: str | Path) -> JournalPartitionRole | None:
    """Return the journal-extension role encoded by an exact seed filename."""
    return _JOURNAL_PARTITIONS.get(Path(path).name)


def stage4_partition_role(path: str | Path) -> Stage4PartitionRole | None:
    """Return the sealed Stage 4 role encoded by an exact seed filename."""
    return _STAGE4_PARTITIONS.get(Path(path).name)


def require_checkpoint_selection_partition(path: str | Path) -> None:
    """Prevent test partitions from entering training/checkpoint selection."""
    role = stage4_partition_role(path)
    if role is not None and role != "validation":
        raise ValueError(
            f"checkpoint selection requires the Stage 4 validation partition, got {role}"
        )
    journal_role = journal_partition_role(path)
    if journal_role is not None and journal_role != "validation":
        raise ValueError(
            f"checkpoint selection requires the journal validation partition, got {journal_role}"
        )


def reject_stage4_test_partition(path: str | Path, consumer: str) -> None:
    """Block accidental trainer access to every sealed Stage 4 test partition."""
    role = stage4_partition_role(path)
    if role in {"confirmation_test", "safety_test", "sealed_test", "ood_test"}:
        raise ValueError(f"{consumer} cannot access sealed Stage 4 {role} seeds")
    journal_role = journal_partition_role(path)
    if journal_role in {"test", "ood"}:
        raise ValueError(f"{consumer} cannot access protected journal {journal_role} seeds")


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


def require_journal_partition(
    seed_file: str | Path,
    expected: JournalPartitionRole,
    freeze_manifest: str | Path | None = None,
) -> list[int]:
    """Require an exact journal role and a completed freeze for test/OOD access."""
    role = journal_partition_role(seed_file)
    if role != expected:
        raise ValueError(f"expected journal {expected} seeds, got {role!r}: {seed_file}")
    if expected in {"test", "ood"}:
        if freeze_manifest is None:
            raise ValueError(f"journal {expected} access requires a freeze manifest")
        manifest_path = Path(freeze_manifest)
        if not manifest_path.is_file():
            raise ValueError(f"freeze manifest does not exist: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.get("status") != "frozen":
            raise ValueError("freeze manifest does not declare status=frozen")
    return load_seed_file(seed_file)


def validate_seed_partitions(validation: list[int], final_test: list[int]) -> None:
    """Reject leakage between checkpoint-selection and final-test seeds."""
    overlap = sorted(set(validation) & set(final_test))
    if overlap:
        raise ValueError(f"validation and final-test seed sets overlap: {overlap}")
