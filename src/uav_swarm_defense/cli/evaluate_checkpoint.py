"""Deterministically evaluate a Stage 2 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    """Run checkpoint evaluation and print aggregate metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    environment = parser.add_mutually_exclusive_group(required=True)
    environment.add_argument("--env-config")
    environment.add_argument(
        "--use-checkpoint-env",
        action="store_true",
        help="evaluate with the fully resolved environment saved in the checkpoint",
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--actor-top-k",
        type=int,
        help="relation-actor edge override; use 0 for full",
    )
    args = parser.parse_args()
    if args.seed_file:
        seeds = json.loads(Path(args.seed_file).read_text(encoding="utf-8"))
    else:
        seeds = list(range(args.episodes))
    seeds = [int(seed) for seed in seeds[: args.episodes]]
    if args.use_checkpoint_env:
        checkpoint = load_checkpoint(args.checkpoint)
        environment_config = EnvironmentConfig.model_validate(checkpoint["environment_config"])
    else:
        environment_config = load_config(args.env_config)
    _rows, summary = evaluate_checkpoint(
        args.checkpoint,
        environment_config,
        seeds,
        args.output,
        select_device(args.device),
        args.actor_top_k,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
