#!/usr/bin/env python
"""Open the Stage 4.1 confirmation partition only after architecture freeze."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from freeze_stage41_architecture import _checkpoints


def main() -> int:
    marker = Path("reports/stage41_architecture_freeze.json")
    if not marker.is_file():
        raise FileNotFoundError("freeze Stage 4.1 architecture before confirmation evaluation")
    freeze = json.loads(marker.read_text(encoding="utf-8"))
    if freeze.get("confirmation_partition_opened") is not False:
        raise ValueError("invalid or previously opened architecture freeze marker")
    output = Path("outputs/stage4/stage41_confirmation")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite confirmation output: {output}")
    checkpoints = [path.as_posix() for paths in _checkpoints().values() for path in paths]
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        "configs/stage2/fixed_team_multi_wave.yaml",
        "--seed-file",
        "configs/evaluation/stage4_confirmation_test_seeds.json",
        "--checkpoints",
        *checkpoints,
        "--output",
        output.as_posix(),
        "--device",
        "cuda",
    ]
    status = subprocess.run(command, check=False).returncode
    if status:
        return status
    freeze["confirmation_partition_opened"] = True
    freeze["confirmation_output"] = output.as_posix()
    marker.write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
