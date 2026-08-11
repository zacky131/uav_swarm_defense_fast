#!/usr/bin/env python
"""Freeze the complete Stage 4 architecture before OOD seed access."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    destination = Path("reports/stage4_architecture_freeze.json")
    if destination.exists():
        raise FileExistsError(f"refusing to replace architecture freeze: {destination}")
    if Path("reports/stage46_ood_access.json").exists():
        raise RuntimeError("OOD access was recorded before the architecture freeze")
    inputs = (
        Path("reports/stage41_architecture_freeze.json"),
        Path("reports/stage42_retention_freeze.json"),
        Path("reports/stage43_safety_freeze.json"),
        Path("reports/stage44_architecture_freeze.json"),
        Path("reports/stage45_sparse_execution.md"),
        Path("configs/experiments/stage46_variable_resources.json"),
    )
    missing = [path.as_posix() for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"architecture evidence is incomplete: {missing}")
    resource_matrix = inputs[-1]
    checkpoints = [
        Path(f"runs/stage4_da_penalty_low_final_seed{seed}/checkpoints/best_mission.pt")
        for seed in range(5)
    ]
    missing_checkpoints = [path.as_posix() for path in checkpoints if not path.is_file()]
    if missing_checkpoints:
        raise FileNotFoundError(f"selected checkpoints are incomplete: {missing_checkpoints}")
    payload = {
        "status": "frozen_before_ood_access",
        "actor": "distance_relation_actor",
        "critic": "M2_team_value",
        "primary_safety_intervention": "reward_low_training_penalty",
        "secondary_safety_intervention": "CBF_projection",
        "hierarchical_allocator_retained": False,
        "deployed_controller": "H0_continuous_distance_relation_controller",
        "sparse_backend_default": "padded_dense",
        "packed_sparse_status": "numerically_equivalent_memory_diagnostic_not_latency_default",
        "resource_operation": "fixed_capacity_masks_and_exogenous_failure_events",
        "resource_matrix": resource_matrix.as_posix(),
        "resource_matrix_sha256": _sha256(resource_matrix),
        "evidence": {path.as_posix(): _sha256(path) for path in inputs[:-1]},
        "primary_checkpoints": [
            {"path": path.as_posix(), "sha256": _sha256(path)} for path in checkpoints
        ],
        "ood_partition_opened": False,
        "claim_boundary": (
            "The freeze authorizes capacity-bounded OOD evaluation of the retained "
            "continuous controller; it does not revive the rejected hierarchy."
        ),
    }
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
