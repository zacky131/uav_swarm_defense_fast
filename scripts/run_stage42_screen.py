#!/usr/bin/env python
"""Evaluate all Stage 4.2 seed-0 bridge variants on validation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from run_stage42_training import VARIANTS


def main() -> int:
    output = Path("outputs/stage4/stage42_bridge_validation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Stage 4.2 screen: {output}")
    checkpoints = [
        "runs/stage3_p1_relation_distance_phaseb_seed0/checkpoints/best_mission.pt",
        *[
            f"runs/stage4_reach_{variant}_bridge_seed0/checkpoints/best_mission.pt"
            for variant in VARIANTS
        ],
    ]
    missing = [path for path in checkpoints if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete Stage 4.2 bridge screen: {missing}")
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        "configs/stage2/fixed_layout_mixed_curriculum.yaml",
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
