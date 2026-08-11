"""Inspect graph checkpoint schema, transfer provenance, and learned sizes."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.learning.checkpointing import load_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    result = {
        "schema_version": checkpoint["schema_version"],
        "package_version": checkpoint["package_version"],
        "algorithm": checkpoint["algorithm"],
        "global_step": checkpoint["global_step"],
        "graph_schema": checkpoint.get("graph_schema"),
        "best_evaluation_metrics": checkpoint.get("best_evaluation_metrics"),
        "transfer": checkpoint.get("transfer_metadata"),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
