"""Inspect Stage 2 checkpoint metadata without constructing an environment."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.learning.checkpointing import load_checkpoint


def main() -> int:
    """Print architecture, dimensions, configuration, step, and best metric."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    learning = checkpoint["learning_config"]
    layout = checkpoint["observation_layout"]
    summary = {
        "schema_version": checkpoint["schema_version"],
        "package_version": checkpoint["package_version"],
        "algorithm": checkpoint["algorithm"],
        "global_step": checkpoint["global_step"],
        "best_evaluation_metric": checkpoint["best_evaluation_metric"],
        "observation_dim": layout["flat_dim"],
        "ego_dim": layout["ego_dim"],
        "hidden_sizes": learning["hidden_sizes"],
        "activation": learning["activation"],
        "action_space": checkpoint["action_space_description"],
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
