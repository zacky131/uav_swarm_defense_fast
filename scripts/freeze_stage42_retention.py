#!/usr/bin/env python
"""Freeze at most two observed variants after the seed-0 validation screen."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from run_stage42_training import VARIANTS

OBSERVED_VARIANTS = tuple(variant for variant in VARIANTS if variant != "oracle")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retained",
        nargs="+",
        choices=OBSERVED_VARIANTS,
        required=True,
    )
    args = parser.parse_args()
    if len(args.retained) > 2 or len(set(args.retained)) != len(args.retained):
        raise ValueError("retain one or two unique observed variants")
    marker = Path("reports/stage42_retention_freeze.json")
    if marker.exists():
        raise FileExistsError(f"refusing to replace Stage 4.2 retention freeze: {marker}")
    summary = Path("outputs/stage4/stage42_bridge_validation/comparison_summary.json")
    if not summary.is_file():
        raise FileNotFoundError("run the complete Stage 4.2 bridge validation screen first")
    payload = summary.read_bytes()
    result = {
        "status": "observed_variants_frozen_on_validation",
        "selection_partition": "stage4_validation_seeds",
        "retained_observed_variants": args.retained,
        "oracle_final_diagnostic_required": True,
        "validation_summary_path": summary.as_posix(),
        "validation_summary_sha256": hashlib.sha256(payload).hexdigest(),
    }
    marker.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
