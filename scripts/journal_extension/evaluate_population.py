"""Evaluate one retained learned checkpoint across tested populations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    POPULATIONS,
    STAGE3_FLAT_4D12_CONFIG,
    hardware_metadata,
    require_frozen_checkpoint,
    require_mixed_checkpoint_protocol,
    require_partition,
    sha256_file,
    unique_output_directory,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.artifacts import completed_evaluation_output
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--condition", choices=("fixed", "mixed"), required=True)
    parser.add_argument("--training-seed", type=int, choices=range(5), required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--partition", choices=("development", "test"), default="test")
    parser.add_argument("--freeze-manifest")
    parser.add_argument(
        "--populations", nargs="+", choices=sorted(POPULATIONS), default=sorted(POPULATIONS)
    )
    parser.add_argument("--actor-top-k", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="verify and skip complete populations; refuse partial or mismatched outputs",
    )
    args = parser.parse_args()

    seeds = require_partition(args.seed_file, args.partition, args.freeze_manifest)
    if (
        args.condition == "fixed"
        and args.method in {"m2", "flat_ippo"}
        and set(args.populations) != {"4d12a"}
    ):
        raise ValueError("fixed M2 and flat-IPPO checkpoints support only --populations 4d12a")
    checkpoint_hash = sha256_file(args.checkpoint)
    require_mixed_checkpoint_protocol(args.checkpoint, args.condition)
    if args.partition == "test":
        require_frozen_checkpoint(
            args.freeze_manifest,
            args.condition,
            args.method,
            args.training_seed,
            checkpoint_hash,
        )
    if args.resume:
        root = Path(args.output)
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = unique_output_directory(args.output)
    summaries = {}
    for population_name in args.populations:
        uses_stage3_flat_layout = (
            args.condition == "fixed"
            and args.method in {"m2", "flat_ippo"}
            and population_name == "4d12a"
        )
        config_path = (
            STAGE3_FLAT_4D12_CONFIG
            if uses_stage3_flat_layout
            else POPULATIONS[population_name]
        )
        config = load_config(config_path)
        target = root / population_name
        expected_metadata = {
            "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
            "method": args.method,
            "condition": args.condition,
            "training_seed": args.training_seed,
            "population": population_name,
            "partition": args.partition,
            "seed_file": str(Path(args.seed_file).resolve()),
            "seed_file_sha256": sha256_file(args.seed_file),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "actor_top_k": args.actor_top_k,
            "environment_config_source": str(Path(config_path).resolve()),
            "layout_variant": (
                "stage3_flat_4d20a_capacity"
                if uses_stage3_flat_layout
                else "journal_8d40a_capacity"
            ),
        }
        if target.exists() and any(target.iterdir()):
            if args.resume and completed_evaluation_output(target, seeds, expected_metadata):
                summaries[population_name] = json.loads(
                    (target / "aggregate_metrics.json").read_text(encoding="utf-8")
                )
                print(f"verified complete; skipping {target}")
                continue
            raise RuntimeError(
                f"refusing partial or mismatched evaluation output: {target}; "
                "move it aside before rerunning"
            )
        _rows, summary = evaluate_checkpoint(
            args.checkpoint,
            config,
            seeds,
            target,
            select_device(args.device),
            args.actor_top_k,
        )
        config.save_resolved(target / "resolved_environment_config.json")
        metadata = {
            **hardware_metadata(),
            **expected_metadata,
        }
        write_json(target / "journal_metadata.json", metadata)
        summaries[population_name] = summary
    write_json(root / "population_summaries.json", summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
