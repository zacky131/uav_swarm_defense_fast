"""Deterministically evaluate a Stage 2 checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    """Run checkpoint evaluation and print aggregate metrics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.seed_file:
        seeds = json.loads(Path(args.seed_file).read_text(encoding="utf-8"))
    else:
        seeds = list(range(args.episodes))
    seeds = [int(seed) for seed in seeds[: args.episodes]]
    _rows, summary = evaluate_checkpoint(
        args.checkpoint,
        load_config(args.env_config),
        seeds,
        args.output,
        select_device(args.device),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
