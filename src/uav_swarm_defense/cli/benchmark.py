"""Benchmark headless environment throughput."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.benchmark import benchmark_environment


def main() -> int:
    """Run a measured random-action throughput benchmark."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = benchmark_environment(load_config(args.config), args.steps, args.seed)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
