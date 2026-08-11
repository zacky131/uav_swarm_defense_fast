#!/usr/bin/env python
"""Freeze two ranked validation-selected safety interventions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

INTERVENTIONS = ("cbf", "mpc", "reward_low", "reward_medium", "reward_high")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _candidate(method: str, intervention: str, config_text: str, rank: int) -> dict[str, object]:
    config = Path(config_text)
    if intervention.startswith("reward_"):
        weight = intervention.removeprefix("reward_")
        screen = Path(
            f"outputs/stage4/safety_screen/{method}_reward_{weight}/aggregate_metrics.json"
        )
    else:
        screen = Path(
            f"outputs/stage4/safety_screen/{method}_{intervention}/aggregate_metrics.json"
        )
    if not screen.is_file() or not config.is_file():
        raise FileNotFoundError(
            f"validation screen and config are required for {method} + {intervention}"
        )
    return {
        "validation_rank": rank,
        "method": method,
        "intervention": intervention,
        "config_path": config.as_posix(),
        "config_sha256": _sha256(config),
        "validation_screen_path": screen.as_posix(),
        "validation_screen_sha256": _sha256(screen),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for prefix in ("primary", "secondary"):
        parser.add_argument(
            f"--{prefix}-intervention",
            choices=INTERVENTIONS,
            required=True,
        )
        parser.add_argument(
            f"--{prefix}-method",
            choices=("da", "dac"),
            required=True,
        )
        parser.add_argument(f"--{prefix}-config", required=True)
    args = parser.parse_args()
    marker = Path("reports/stage43_safety_freeze.json")
    if marker.exists():
        raise FileExistsError(f"refusing to replace safety freeze marker: {marker}")
    candidates = [
        _candidate(
            args.primary_method,
            args.primary_intervention,
            args.primary_config,
            1,
        ),
        _candidate(
            args.secondary_method,
            args.secondary_intervention,
            args.secondary_config,
            2,
        ),
    ]
    identities = {(candidate["method"], candidate["intervention"]) for candidate in candidates}
    if len(identities) != 2:
        raise ValueError("primary and secondary safety candidates must differ")
    if candidates[0]["intervention"] == candidates[1]["intervention"]:
        raise ValueError("retain two distinct safety intervention types")
    architecture_marker = Path("reports/stage41_architecture_freeze.json")
    if not architecture_marker.is_file():
        raise FileNotFoundError("Stage 4.1 architecture must be frozen first")
    architecture = json.loads(architecture_marker.read_text(encoding="utf-8"))
    selected_method = {"D-A": "da", "D-AC": "dac"}[architecture["selected_candidate"]]
    if candidates[0]["method"] != selected_method:
        raise ValueError("primary safety candidate must use the frozen Stage 4.1 architecture")
    result = {
        "status": "two_safety_interventions_frozen_before_safety_test",
        "selection_partition": "stage4_validation_seeds",
        "base_architecture": architecture["selected_candidate"],
        "architecture_freeze_path": architecture_marker.as_posix(),
        "architecture_freeze_sha256": _sha256(architecture_marker),
        "candidates": candidates,
        "safety_test_opened": False,
        "formal_guarantee": False,
    }
    marker.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
