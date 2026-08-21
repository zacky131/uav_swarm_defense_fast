"""Frozen paths and resume guards for the bounded KBS final-completion stage."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from scripts.kbs.common import (
    BRIDGE_ENV,
    COMMON_TEST_SEEDS,
    FINAL_ENV,
    ROOT,
    VALIDATION_SEEDS,
    complete_evaluation,
    complete_run,
)
from scripts.kbs.final_strengthening_common import CONFIRMATORY_SEEDS, sha256

TRAINING_SEEDS = tuple(range(5))
SMOKE_SEED = 9911
REACHABILITY_K1_CONFIG = Path("configs/kbs/reachability_k1.yaml")
REACHABILITY_K2_CONFIG = Path("configs/learning/stage3_reachability_topk.yaml")
PROTOCOL_FREEZE = Path("reports/kbs_final_completion/reachability_k1_freeze.json")
CHECKPOINT_FREEZE = Path("reports/kbs_final_completion/reachability_k1_selected_checkpoints.json")
OUTPUT_ROOT = ROOT / "outputs/kbs_reachability_k1"


def run_name(phase: str, seed: int, *, smoke: bool = False) -> str:
    """Return an isolated Reachability-k1 run name."""
    if phase not in {"bridge", "final"}:
        raise ValueError(f"unknown training phase {phase}")
    prefix = "smoke_" if smoke else ""
    return f"{prefix}kbs_reachability_k1_{phase}_seed{seed}"


def checkpoint(seed: int) -> Path:
    """Return one validation-selected final Reachability-k1 checkpoint."""
    return ROOT / "runs" / run_name("final", seed) / "checkpoints/best_mission.pt"


def complete_training(phase: str, seed: int) -> bool:
    """Verify a completed training phase or refuse ambiguous partial reuse."""
    expected = 200_000 if phase == "bridge" else 500_000
    return complete_run(run_name(phase, seed), expected)


def decode_row(row: dict[str, Any]) -> dict[str, Any]:
    """Decode a resume-safe evaluator CSV row."""
    decoded: dict[str, Any] = {}
    for key, value in row.items():
        if value in {"True", "False"}:
            decoded[key] = value == "True"
            continue
        if isinstance(value, str) and value.startswith("["):
            try:
                decoded[key] = json.loads(value)
                continue
            except json.JSONDecodeError:
                pass
        try:
            decoded[key] = float(value)
        except (TypeError, ValueError):
            decoded[key] = value
    return decoded


def complete_or_absent(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    """Return a complete evaluation, or refuse partial/ambiguous output."""
    if not directory.exists():
        return None
    rows = complete_evaluation(directory, seeds)
    if rows is None:
        raise RuntimeError(f"refusing incomplete evaluation directory {directory}")
    return rows


def require_protocol_freeze() -> dict[str, Any]:
    """Validate every file recorded by the pre-training protocol freeze."""
    target = ROOT / PROTOCOL_FREEZE
    if not target.is_file():
        raise RuntimeError("Reachability-k1 protocol is not frozen")
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("training_seeds") != list(TRAINING_SEEDS):
        raise RuntimeError("unexpected Reachability-k1 training seeds")
    for record in payload.get("files", []):
        source = ROOT / record["path"]
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise RuntimeError(f"frozen file changed or is missing: {record['path']}")
    return payload


def require_checkpoint_freeze() -> dict[str, Any]:
    """Validate all five selected checkpoints before evaluation access."""
    target = ROOT / CHECKPOINT_FREEZE
    if not target.is_file():
        raise RuntimeError("Reachability-k1 selected checkpoints are not frozen")
    payload = json.loads(target.read_text(encoding="utf-8"))
    records = payload.get("checkpoints", [])
    if len(records) != len(TRAINING_SEEDS):
        raise RuntimeError("Reachability-k1 checkpoint freeze is incomplete")
    for record in records:
        source = ROOT / record["path"]
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise RuntimeError(f"frozen checkpoint changed or is missing: {record['path']}")
    return payload


def partition(partition_name: str) -> tuple[Path, Path, str]:
    """Return frozen environment, seed manifest, and output label."""
    if partition_name == "common":
        return FINAL_ENV, COMMON_TEST_SEEDS, "common"
    if partition_name in {"bank", "confirmatory"}:
        return FINAL_ENV, CONFIRMATORY_SEEDS, "bank"
    raise ValueError(partition_name)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read one CSV artifact."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


__all__ = [
    "BRIDGE_ENV",
    "CHECKPOINT_FREEZE",
    "COMMON_TEST_SEEDS",
    "CONFIRMATORY_SEEDS",
    "FINAL_ENV",
    "OUTPUT_ROOT",
    "PROTOCOL_FREEZE",
    "REACHABILITY_K1_CONFIG",
    "REACHABILITY_K2_CONFIG",
    "ROOT",
    "SMOKE_SEED",
    "TRAINING_SEEDS",
    "VALIDATION_SEEDS",
    "checkpoint",
    "complete_or_absent",
    "complete_training",
    "decode_row",
    "partition",
    "require_checkpoint_freeze",
    "require_protocol_freeze",
    "run_name",
]
