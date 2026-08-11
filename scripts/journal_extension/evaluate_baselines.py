"""Evaluate Hungarian or random baselines on the exact journal test seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    POPULATIONS,
    hardware_metadata,
    require_partition,
    sha256_file,
    unique_output_directory,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.aggregations import aggregate_metrics
from uav_swarm_defense.evaluation.rollout import run_episode
from uav_swarm_defense.policies.base import create_policy


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("assignment", "random"), required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--partition", choices=("development", "test"), default="test")
    parser.add_argument("--freeze-manifest")
    parser.add_argument(
        "--populations", nargs="+", choices=sorted(POPULATIONS), default=sorted(POPULATIONS)
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    seeds = require_partition(args.seed_file, args.partition, args.freeze_manifest)
    root = unique_output_directory(args.output)
    policy = create_policy(args.method)
    summaries = {}
    for population_name in args.populations:
        config = load_config(POPULATIONS[population_name])
        target = root / population_name
        target.mkdir()
        env = UAVSwarmDefenseParallelEnv(config)
        rows = [run_episode(env, policy, seed)[0] for seed in seeds]
        env.close()
        fields = sorted(set().union(*(row.keys() for row in rows)))
        with (target / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary = aggregate_metrics(rows)
        write_json(target / "aggregate_metrics.json", summary)
        config.save_resolved(target / "resolved_environment_config.json")
        write_json(
            target / "journal_metadata.json",
            {
                **hardware_metadata(),
                "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
                "method": "hungarian" if args.method == "assignment" else "random",
                "condition": "classical",
                "training_seed": None,
                "population": population_name,
                "partition": args.partition,
                "seed_file": str(Path(args.seed_file).resolve()),
                "seed_file_sha256": sha256_file(args.seed_file),
            },
        )
        summaries[population_name] = summary
    write_json(root / "population_summaries.json", summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
