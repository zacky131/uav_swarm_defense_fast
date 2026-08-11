"""Run the frozen Stage 4 variable-resource OOD matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.variable_resources import (
    ResourceEvent,
    environment_for_resource_case,
    evaluate_variable_resources,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.seeds import load_seed_file, stage4_partition_role


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base-env-config", required=True)
    parser.add_argument(
        "--resource-config",
        default="configs/experiments/stage46_variable_resources.json",
    )
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--architecture-freeze", required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", required=True)
    parser.add_argument("--receipt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if stage4_partition_role(args.seed_file) != "ood_test":
        raise ValueError("variable-resource final evaluation requires the Stage 4 OOD partition")
    architecture_freeze = Path(args.architecture_freeze)
    if not architecture_freeze.is_file():
        raise FileNotFoundError("Stage 4 architecture must be frozen before opening OOD seeds")
    freeze = json.loads(architecture_freeze.read_text(encoding="utf-8"))
    if freeze.get("status") != "frozen_before_ood_access":
        raise ValueError("architecture freeze does not authorize OOD access")
    resource_path = Path(args.resource_config)
    resource: dict[str, Any] = json.loads(resource_path.read_text(encoding="utf-8"))
    if freeze.get("resource_matrix_sha256") != _sha256(resource_path):
        raise ValueError("resource matrix changed after the architecture freeze")
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite OOD results: {destination}")
    seeds = load_seed_file(args.seed_file)
    if args.episodes is not None:
        if args.episodes <= 0:
            raise ValueError("episodes must be positive")
        seeds = seeds[: args.episodes]
    capacity = resource["fixed_maximum_capacities"]
    base = load_config(args.base_env_config)
    device = select_device(args.device)
    summaries: list[dict[str, Any]] = []
    for case in resource["cases"]:
        environment = environment_for_resource_case(
            base,
            maximum_defenders=int(capacity["defenders"]),
            maximum_attackers=int(capacity["attackers"]),
            active_defenders=int(case["active_defenders"]),
            scheduled_attackers=int(case["scheduled_attackers"]),
            name=f"stage46_{case['name']}",
        )
        events = tuple(ResourceEvent(**event) for event in case["events"])
        _, summary = evaluate_variable_resources(
            args.checkpoint,
            environment,
            seeds,
            events,
            case["method"],
            int(resource["option_interval"]),
            destination / case["name"],
            device,
        )
        summary["case"] = case["name"]
        summaries.append(summary)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    receipt = {
        "partition": "stage4_ood_test_seeds",
        "scenario_count": len(seeds),
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": _sha256(Path(args.checkpoint)),
        "architecture_freeze": architecture_freeze.as_posix(),
        "architecture_freeze_sha256": _sha256(architecture_freeze),
        "resource_matrix": resource_path.as_posix(),
        "resource_matrix_sha256": _sha256(resource_path),
        "output": destination.as_posix(),
    }
    receipt_path = Path(args.receipt) if args.receipt else destination / "ood_access.json"
    if receipt_path.exists():
        raise FileExistsError(f"refusing to overwrite OOD access receipt: {receipt_path}")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(destination / "comparison_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
