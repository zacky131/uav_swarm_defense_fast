"""Export a deterministic paired-evaluation scenario to JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.scenarios.generator import generate_scenario


def main() -> int:
    """Generate and save one fully specified scenario."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(generate_scenario(load_config(args.config), args.seed), indent=2) + "\n"
    )
    print(f"Saved deterministic scenario to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
