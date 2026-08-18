"""Frozen definitions and guards for the final KBS mechanism ablations."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.kbs.common import (
    COMMON_TEST_SEEDS,
    FINAL_ENV,
    ROOT,
    complete_evaluation,
    complete_run,
)
from scripts.kbs.final_strengthening_common import CONFIRMATORY_SEEDS, sha256

TRAINING_SEEDS = tuple(range(5))
SMOKE_SEED = 9911
CANONICAL_CONFIG = Path("configs/kbs/topk_k1.yaml")
RANDOM_CONFIG = Path("configs/kbs_random_k1.yaml")
SHARED_CONFIG = Path("configs/kbs_untyped_k1.yaml")
PROTOCOL_FREEZE_JSON = Path("reports/kbs_final_mechanism_ablations_freeze.json")
CHECKPOINT_FREEZE_JSON = Path("reports/kbs_final_mechanism_selected_checkpoints.json")
OUTPUT_ROOT = ROOT / "outputs/kbs_final_mechanism_ablations"


@dataclass(frozen=True)
class MechanismMethod:
    """One immutable mechanism-ablation definition."""

    slug: str
    label: str
    config: Path
    actor_encoder: str


METHODS = {
    "random_k1": MechanismMethod(
        "random_k1",
        "Random-k1",
        RANDOM_CONFIG,
        "relation_distance_random",
    ),
    "untyped_k1": MechanismMethod(
        "untyped_k1",
        "Untyped/shared-message k1",
        SHARED_CONFIG,
        "relation_distance_shared",
    ),
}


def run_name(method: str, phase: str, seed: int, *, smoke: bool = False) -> str:
    """Return an isolated immutable run name."""
    if method not in METHODS or phase not in {"bridge", "final"}:
        raise ValueError(f"unknown method/phase: {method}/{phase}")
    prefix = "smoke_" if smoke else ""
    return f"{prefix}kbs_{method}_{phase}_seed{seed}"


def checkpoint(method: str, seed: int) -> Path:
    """Return one validation-selected final checkpoint."""
    return ROOT / "runs" / run_name(method, "final", seed) / "checkpoints/best_mission.pt"


def canonical_checkpoint(seed: int) -> Path:
    """Return one frozen canonical k=1 checkpoint without retraining it."""
    return ROOT / f"runs/kbs_topk_k1_final_seed{seed}/checkpoints/best_mission.pt"


def partition_definition(partition: str) -> tuple[Path, Path, str]:
    """Return environment, immutable seed manifest, and output label."""
    if partition == "common":
        return FINAL_ENV, COMMON_TEST_SEEDS, "common"
    if partition in {"bank", "confirmatory"}:
        return FINAL_ENV, CONFIRMATORY_SEEDS, "bank"
    raise ValueError(f"unknown evaluation partition {partition}")


def read_rows(path: str | Path) -> list[dict[str, str]]:
    """Read one CSV artifact."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def decode_row(row: dict[str, Any]) -> dict[str, Any]:
    """Decode scalar and JSON values from a resume-safe CSV row."""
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
    """Verify and return a complete evaluation or refuse a partial directory."""
    if not directory.exists():
        return None
    rows = complete_evaluation(directory, seeds)
    if rows is None:
        raise RuntimeError(
            f"refusing incomplete evaluation directory {directory}; inspect or move it aside"
        )
    return rows


def require_protocol_freeze() -> dict[str, Any]:
    """Require the protocol registry and validate every frozen input digest."""
    target = ROOT / PROTOCOL_FREEZE_JSON
    if not target.is_file():
        raise RuntimeError("missing protocol freeze; run freeze_final_mechanism_ablations first")
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("training_seeds") != list(TRAINING_SEEDS):
        raise RuntimeError("protocol freeze has unexpected training seeds")
    for record in payload.get("files", []):
        source = ROOT / record["path"]
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise RuntimeError(f"frozen file changed or is missing: {record['path']}")
    return payload


def require_checkpoint_freeze() -> dict[str, Any]:
    """Require all ten selected checkpoints and verify their digests."""
    target = ROOT / CHECKPOINT_FREEZE_JSON
    if not target.is_file():
        raise RuntimeError("selected checkpoints are not frozen")
    payload = json.loads(target.read_text(encoding="utf-8"))
    records = payload.get("checkpoints", [])
    if len(records) != len(METHODS) * len(TRAINING_SEEDS):
        raise RuntimeError("checkpoint freeze is incomplete")
    for record in records:
        source = ROOT / record["path"]
        if not source.is_file() or sha256(source) != record["sha256"]:
            raise RuntimeError(f"frozen checkpoint changed or is missing: {record['path']}")
    return payload


def complete_training(method: str, phase: str, seed: int) -> bool:
    """Verify a complete run or refuse ambiguous partial reuse."""
    expected = 200_000 if phase == "bridge" else 500_000
    return complete_run(run_name(method, phase, seed), expected)
