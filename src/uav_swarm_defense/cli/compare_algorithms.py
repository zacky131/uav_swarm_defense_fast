"""Compare heuristics and learned policies using paired scenario seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.paired_evaluation import compare_policies
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    """Run paired evaluation and print its summary table as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--heuristics", nargs="*", default=[])
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--allow-oracle-diagnostic",
        action="store_true",
        help="permit explicitly non-deployable oracle checkpoints",
    )
    args = parser.parse_args()
    seeds = [int(seed) for seed in json.loads(Path(args.seed_file).read_text(encoding="utf-8"))]
    summary = compare_policies(
        load_config(args.env_config),
        seeds,
        args.heuristics,
        args.checkpoints,
        args.output,
        select_device(args.device),
        allow_oracle_diagnostic=args.allow_oracle_diagnostic,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
