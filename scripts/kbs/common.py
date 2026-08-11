"""Frozen paths and guarded artifact helpers for the KBS study."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BRIDGE_ENV = Path("configs/stage2/fixed_layout_mixed_curriculum.yaml")
FINAL_ENV = Path("configs/stage2/fixed_team_multi_wave.yaml")
VALIDATION_SEEDS = Path("configs/evaluation/stage3_validation_seeds.json")
COMMON_TEST_SEEDS = Path("configs/evaluation/stage3_sealed_test_seeds.json")
OOD_SEEDS = Path("configs/evaluation/stage3_ood_test_seeds.json")

CONDITIONS = {
    "flat_m2": Path("configs/kbs/flat_m2.yaml"),
    "distance_geometry_only": Path("configs/kbs/distance_geometry_only_m2.yaml"),
    "distance_graph_critic": Path("configs/kbs/distance_graph_critic.yaml"),
}

TOPK_CONDITIONS = {
    "k1": Path("configs/kbs/topk_k1.yaml"),
    "k4": Path("configs/kbs/topk_k4.yaml"),
    "all_valid": Path("configs/kbs/topk_all_valid.yaml"),
}

OOD_CONFIGS = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)


def load_seeds(path: Path) -> list[int]:
    """Load one repository-relative integer seed manifest."""
    return [int(value) for value in json.loads((ROOT / path).read_text(encoding="utf-8"))]


def run_name(condition: str, phase: str, seed: int) -> str:
    """Return the immutable KBS run-directory name."""
    return f"kbs_{condition}_{phase}_seed{seed}"


def complete_run(name: str, expected_steps: int) -> bool:
    """Validate a completed run or refuse ambiguous partial reuse."""
    run = ROOT / "runs" / name
    if not run.exists():
        return False
    required = (
        run / "manifest.json",
        run / "training_metrics.csv",
        run / "evaluation_metrics.csv",
        run / "checkpoints" / "best_mission.pt",
        run / "checkpoints" / "latest.pt",
    )
    if not all(path.is_file() and path.stat().st_size for path in required):
        raise RuntimeError(f"refusing incomplete run directory: {run}")
    with (run / "training_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or int(rows[-1]["global_step"]) != expected_steps:
        raise RuntimeError(f"{run} does not end at exactly {expected_steps} transitions")
    return True


def complete_evaluation(directory: Path, seeds: list[int]) -> list[dict[str, Any]] | None:
    """Return complete episode rows, or None for an absent/incomplete unit."""
    metrics = directory / "episode_metrics.csv"
    aggregate = directory / "aggregate_metrics.json"
    if not metrics.is_file() or not aggregate.is_file():
        return None
    with metrics.open(newline="", encoding="utf-8") as stream:
        rows: list[dict[str, Any]] = list(csv.DictReader(stream))
    summary = json.loads(aggregate.read_text(encoding="utf-8"))
    observed = [int(row["episode_seed"]) for row in rows]
    if observed != seeds or int(summary["episodes"]) != len(seeds):
        return None
    return rows
