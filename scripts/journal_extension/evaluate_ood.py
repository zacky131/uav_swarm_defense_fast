"""Evaluate one frozen learned checkpoint under isolated robustness conditions."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    OOD_CONDITIONS,
    hardware_metadata,
    require_frozen_checkpoint,
    require_mixed_checkpoint_protocol,
    require_partition,
    sha256_file,
    unique_output_directory,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--condition", choices=("fixed", "mixed"), required=True)
    parser.add_argument("--training-seed", type=int, choices=range(5), required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--freeze-manifest", required=True)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=sorted(OOD_CONDITIONS),
        default=sorted(OOD_CONDITIONS),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    seeds = require_partition(args.seed_file, "ood", args.freeze_manifest)
    checkpoint_hash = sha256_file(args.checkpoint)
    require_mixed_checkpoint_protocol(args.checkpoint, args.condition)
    require_frozen_checkpoint(
        args.freeze_manifest,
        args.condition,
        args.method,
        args.training_seed,
        checkpoint_hash,
    )
    root = unique_output_directory(args.output)
    summaries = {}
    for condition_name in args.conditions:
        config = load_config(OOD_CONDITIONS[condition_name])
        target = root / condition_name
        _rows, summary = evaluate_checkpoint(
            args.checkpoint,
            config,
            seeds,
            target,
            select_device(args.device),
        )
        config.save_resolved(target / "resolved_environment_config.json")
        write_json(
            target / "journal_metadata.json",
            {
                **hardware_metadata(),
                "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
                "method": args.method,
                "condition": args.condition,
                "training_seed": args.training_seed,
                "ood_condition": condition_name,
                "partition": "ood",
                "seed_file": str(Path(args.seed_file).resolve()),
                "seed_file_sha256": sha256_file(args.seed_file),
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "checkpoint_sha256": checkpoint_hash,
            },
        )
        summaries[condition_name] = summary
    write_json(root / "ood_summaries.json", summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
