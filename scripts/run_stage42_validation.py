#!/usr/bin/env python
"""Compare frozen Stage 4.2 finalists and the oracle diagnostic on validation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    output = Path("outputs/stage4/stage42_validation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite reachability validation: {output}")
    marker = Path("reports/stage42_retention_freeze.json")
    if not marker.is_file():
        raise FileNotFoundError("Stage 4.2 retention must be frozen before final validation")
    retained = json.loads(marker.read_text(encoding="utf-8"))["retained_observed_variants"]
    checkpoints = [
        *[
            f"runs/stage3_relation_distance_final_seed{seed}/checkpoints/best_mission.pt"
            for seed in range(3)
        ],
        *[
            f"runs/stage4_reach_{variant}_final_seed{seed}/checkpoints/best_mission.pt"
            for variant in retained
            for seed in range(3)
        ],
        "runs/stage4_reach_oracle_final_seed0/checkpoints/best_mission.pt",
    ]
    missing = [path for path in checkpoints if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete Stage 4.2 seed-0 matrix: {missing}")
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        "configs/stage2/fixed_team_multi_wave.yaml",
        "--seed-file",
        "configs/evaluation/stage4_validation_seeds.json",
        "--checkpoints",
        *checkpoints,
        "--output",
        output.as_posix(),
        "--device",
        "cuda",
        "--allow-oracle-diagnostic",
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
