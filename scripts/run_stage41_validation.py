#!/usr/bin/env python
"""Evaluate the complete Stage 4.1 matrix on validation before freezing."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from freeze_stage41_architecture import _checkpoints


def main() -> int:
    output = Path("outputs/stage4/stage41_validation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Stage 4.1 validation: {output}")
    checkpoints = [path for paths in _checkpoints().values() for path in paths]
    missing = [path.as_posix() for path in checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Stage 4.1 matrix is incomplete: {missing}")
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        "configs/stage2/fixed_team_multi_wave.yaml",
        "--seed-file",
        "configs/evaluation/stage4_validation_seeds.json",
        "--checkpoints",
        *[path.as_posix() for path in checkpoints],
        "--output",
        output.as_posix(),
        "--device",
        "cuda",
    ]
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
