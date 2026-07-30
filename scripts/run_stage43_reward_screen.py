#!/usr/bin/env python
"""Evaluate Stage 4.3 reward-weight sensitivity on unmodified bridge missions."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    output = Path("outputs/stage4/stage43_reward_bridge_validation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite reward screen: {output}")
    checkpoints = [
        "runs/stage3_p1_relation_distance_phaseb_seed0/checkpoints/best_mission.pt",
        "runs/stage4_dac_bridge_seed0/checkpoints/best_mission.pt",
        *[
            f"runs/stage4_{method}_penalty_{weight}_bridge_seed0/checkpoints/best_mission.pt"
            for method in ("da", "dac")
            for weight in ("low", "medium", "high")
        ],
    ]
    missing = [path for path in checkpoints if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete reward-penalty bridge matrix: {missing}")
    return subprocess.run(
        [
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
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
