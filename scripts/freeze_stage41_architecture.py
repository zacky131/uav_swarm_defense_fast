#!/usr/bin/env python
"""Freeze Stage 4.1 architecture paths before opening confirmation seeds."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _checkpoints() -> dict[str, list[Path]]:
    return {
        "D-A": [
            Path(f"runs/stage3_relation_distance_final_seed{seed}/checkpoints/best_mission.pt")
            for seed in range(5)
        ],
        "D-C": [
            Path(
                (
                    f"runs/stage3_flat_graph_critic_final_seed{seed}/"
                    if seed < 3
                    else f"runs/stage4_dc_final_seed{seed}/"
                )
                + "checkpoints/best_mission.pt"
            )
            for seed in range(5)
        ],
        "D-AC": [
            Path(f"runs/stage4_dac_final_seed{seed}/checkpoints/best_mission.pt")
            for seed in range(5)
        ],
        "R-AC": [
            Path(
                (
                    f"runs/stage3_reachability_graph_critic_final_seed{seed}/"
                    if seed < 3
                    else f"runs/stage4_rac_final_seed{seed}/"
                )
                + "checkpoints/best_mission.pt"
            )
            for seed in range(5)
        ],
    }


def main() -> int:
    """Validate the complete matrix and write a content-addressed freeze marker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selected-candidate",
        choices=("D-A", "D-AC"),
        required=True,
        help="validation-only architecture decision",
    )
    args = parser.parse_args()
    marker = Path("reports/stage41_architecture_freeze.json")
    if marker.exists():
        raise FileExistsError(f"refusing to replace architecture freeze: {marker}")
    matrix = _checkpoints()
    missing = [path.as_posix() for paths in matrix.values() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Stage 4.1 matrix is incomplete: {missing}")
    validation_summary = Path("outputs/stage4/stage41_validation/comparison_summary.json")
    if not validation_summary.is_file():
        raise FileNotFoundError("run the complete Stage 4.1 validation comparison before freezing")
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    result = {
        "status": "architecture_frozen_before_confirmation_test",
        "git_commit": commit,
        "selected_candidate": args.selected_candidate,
        "selection_partition": "stage4_validation_seeds",
        "validation_summary_path": validation_summary.as_posix(),
        "validation_summary_sha256": _hash(validation_summary),
        "confirmation_partition_opened": False,
        "checkpoints": {
            method: [{"path": path.as_posix(), "sha256": _hash(path)} for path in paths]
            for method, paths in matrix.items()
        },
    }
    marker.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
