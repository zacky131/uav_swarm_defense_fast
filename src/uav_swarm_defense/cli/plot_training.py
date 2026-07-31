"""Generate static PNG/PDF training dashboards from one or more run directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uav_swarm_defense.learning.visualization import plot_run_training


def build_parser() -> argparse.ArgumentParser:
    """Build the training-plot command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="run directories containing metric CSV files")
    parser.add_argument(
        "--output-dir",
        default="outputs/training_visualizations",
        help="destination for regenerated dashboards",
    )
    return parser


def main() -> int:
    """Render every requested run and print a machine-readable file list."""
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    generated: dict[str, list[str]] = {}
    for value in args.runs:
        run = Path(value)
        paths = plot_run_training(run, output / run.name)
        generated[run.name] = [str(path) for path in paths]
    print(json.dumps(generated, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
