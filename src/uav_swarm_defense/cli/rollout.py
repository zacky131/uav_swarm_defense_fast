"""Run and persist reproducible heuristic-policy evaluation."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.evaluator import evaluate
from uav_swarm_defense.policies.base import create_policy


def main() -> int:
    """Evaluate a selected policy for one or more seeded episodes."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--policy", default="random")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    parser.add_argument("--trajectory", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    _, aggregate = evaluate(
        config,
        create_policy(args.policy),
        args.episodes,
        args.seed,
        args.output,
        args.trajectory,
    )
    print(json.dumps(aggregate, indent=2, sort_keys=True))
    print(f"Saved rollout outputs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
