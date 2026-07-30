#!/usr/bin/env python
"""Evaluate both frozen safety interventions over five policy training seeds."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _raw_checkpoint(method: str, seed: int) -> Path:
    run = (
        f"stage4_dac_final_seed{seed}"
        if method == "dac"
        else f"stage3_relation_distance_final_seed{seed}"
    )
    return Path("runs") / run / "checkpoints/best_mission.pt"


def _command(candidate: dict[str, Any], seed: int, output: Path) -> list[str]:
    method = candidate["method"]
    intervention = candidate["intervention"]
    raw = _raw_checkpoint(method, seed)
    if not raw.is_file():
        raise FileNotFoundError(raw)
    common = [
        "--env-config",
        "configs/stage2/fixed_team_multi_wave.yaml",
        "--seed-file",
        "configs/evaluation/stage4_safety_test_seeds.json",
        "--output",
        output.as_posix(),
        "--hyperparameters-frozen",
    ]
    if intervention.startswith("reward_"):
        weight = intervention.removeprefix("reward_")
        penalty = Path(
            f"runs/stage4_{method}_penalty_{weight}_final_seed{seed}/checkpoints/best_mission.pt"
        )
        if not penalty.is_file():
            raise FileNotFoundError(penalty)
        return [
            sys.executable,
            "-m",
            "uav_swarm_defense.cli.evaluate_reward_penalty_pair",
            "--raw-checkpoint",
            raw.as_posix(),
            "--penalty-checkpoint",
            penalty.as_posix(),
            "--penalty-config",
            candidate["config_path"],
            *common,
        ]
    return [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.evaluate_with_safety_filter",
        "--checkpoint",
        raw.as_posix(),
        "--safety-filter",
        intervention,
        "--safety-config",
        candidate["config_path"],
        *common,
    ]


def main() -> int:
    marker = Path("reports/stage43_safety_freeze.json")
    if not marker.is_file():
        raise FileNotFoundError("freeze safety hyperparameters before safety-test access")
    freeze = json.loads(marker.read_text(encoding="utf-8"))
    if freeze.get("safety_test_opened") is not False:
        raise ValueError("safety test has already been opened")
    for candidate in freeze["candidates"]:
        identity = f"{candidate['method']}_{candidate['intervention']}"
        for seed in range(5):
            output = Path(f"outputs/stage4/safety_test/{identity}_seed{seed}")
            if output.exists():
                raise FileExistsError(f"refusing to overwrite safety-test result: {output}")
            status = subprocess.run(
                _command(candidate, seed, output),
                check=False,
            ).returncode
            if status:
                return status
    freeze["safety_test_opened"] = True
    freeze["safety_test_output"] = "outputs/stage4/safety_test"
    marker.write_text(
        json.dumps(freeze, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
