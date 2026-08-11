"""Evaluate H0/H1/H2/H3 and switching-aware classical allocation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.evaluation.hierarchy_evaluation import (
    evaluate_hierarchy,
    restore_hierarchy,
)
from uav_swarm_defense.hierarchy.controller import AssignmentConditionedController
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.seeds import load_seed_file, stage4_partition_role
from uav_swarm_defense.safety.cbf_filter import CBFConfig, CBFSafetyFilter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hierarchy-checkpoint", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--option-interval", type=int, default=10)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("h0", "hungarian", "learned", "learned_cbf", "switching", "switching_cbf"),
        default=("h0", "hungarian", "learned", "learned_cbf", "switching", "switching_cbf"),
    )
    parser.add_argument("--safety-config", default="configs/safety/cbf_default.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    role = stage4_partition_role(args.seed_file)
    if role in {"confirmation_test", "safety_test", "ood_test"}:
        raise ValueError(f"hierarchy development evaluator cannot consume {role}")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite hierarchy evaluation: {output}")
    device = select_device(args.device)
    environment = load_config(args.env_config)
    hierarchy, payload = restore_hierarchy(args.hierarchy_checkpoint, device)
    low_level, _ = restore_algorithm(
        payload["low_level_checkpoint"],
        device,
        actor_only=True,
    )
    controller = AssignmentConditionedController(low_level, device)
    seeds = load_seed_file(args.seed_file)
    if args.episodes is not None:
        seeds = seeds[: args.episodes]
    safety_values = yaml.safe_load(Path(args.safety_config).read_text(encoding="utf-8"))
    summaries = []
    for method in args.methods:
        base_method = method.removesuffix("_cbf")
        safety_filter = (
            CBFSafetyFilter(CBFConfig(**safety_values)) if method.endswith("_cbf") else None
        )
        _, summary = evaluate_hierarchy(
            hierarchy,
            controller,
            environment,
            seeds,
            base_method,
            args.option_interval,
            output / method,
            device,
            safety_filter,
        )
        summary["label"] = method
        summaries.append(summary)
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
