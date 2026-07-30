#!/usr/bin/env python
"""Seal a validation-selected safety configuration before safety-test access."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervention", choices=("cbf", "mpc"), required=True)
    parser.add_argument("--method", choices=("da", "dac"), required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    marker = Path("reports/stage43_safety_freeze.json")
    if marker.exists():
        raise FileExistsError(f"refusing to replace safety freeze marker: {marker}")
    screen = Path(
        f"outputs/stage4/safety_screen/{args.method}_{args.intervention}/aggregate_metrics.json"
    )
    config = Path(args.config)
    if not screen.is_file() or not config.is_file():
        raise FileNotFoundError("validation screen and safety config must exist")
    result = {
        "status": "safety_hyperparameters_frozen_before_safety_test",
        "selection_partition": "stage4_validation_seeds",
        "intervention": args.intervention,
        "method": args.method,
        "config_path": config.as_posix(),
        "config_sha256": _sha256(config),
        "validation_screen_path": screen.as_posix(),
        "validation_screen_sha256": _sha256(screen),
        "safety_test_opened": False,
        "formal_guarantee": False,
    }
    marker.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(marker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
