"""Run one guarded mixed-population learned-method seed in the foreground."""

from __future__ import annotations

import argparse
from pathlib import Path

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    sha256_file,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.seeds import (
    reject_stage4_test_partition,
    require_checkpoint_selection_partition,
)
from uav_swarm_defense.learning.trainer import Trainer

METHOD_CONFIGS = {
    "distance": "configs/journal_extension/learning_mixed_distance.yaml",
    "relation_full": "configs/journal_extension/learning_mixed_relation_full.yaml",
    "deepsets": "configs/journal_extension/learning_mixed_deepsets.yaml",
    "reachability_topk": ("configs/journal_extension/learning_mixed_reachability_topk.yaml"),
    "m2": "configs/journal_extension/learning_mixed_m2.yaml",
    "flat_ippo": "configs/journal_extension/learning_mixed_flat_ippo.yaml",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(METHOD_CONFIGS))
    parser.add_argument("--seed", type=int, choices=range(5), required=True)
    parser.add_argument("--run-name")
    parser.add_argument(
        "--resume",
        help="resume this run from its latest or interrupt checkpoint",
    )
    parser.add_argument("--device")
    parser.add_argument("--progress", action="store_true")
    args = parser.parse_args()

    learning = load_training_config(METHOD_CONFIGS[args.method])
    if learning.experiment_protocol != JOURNAL_PROTOCOL_VERSION:
        raise ValueError(
            "mixed training config has the wrong experiment protocol: "
            f"{learning.experiment_protocol!r}"
        )
    learning.seed = args.seed
    if args.device:
        learning.device = args.device
    if learning.validation_seed_file is None:
        raise ValueError("journal training requires validation seeds")
    require_checkpoint_selection_partition(learning.validation_seed_file)
    reject_stage4_test_partition(learning.validation_seed_file, "journal trainer")
    if learning.final_test_seed_file is not None:
        raise ValueError("journal trainer must not receive a final test or OOD seed file")
    expected = {
        "configs/journal_extension/population_3d8a.yaml",
        "configs/journal_extension/population_4d12a.yaml",
        "configs/journal_extension/population_5d16a.yaml",
        "configs/journal_extension/population_6d24a.yaml",
    }
    if set(learning.training_population_config_files) != expected:
        raise ValueError("mixed training must use the four balanced development populations")

    if args.resume:
        resumed = load_checkpoint(args.resume, "cpu")
        resumed_protocol = resumed.get("learning_config", {}).get("experiment_protocol")
        if resumed_protocol != JOURNAL_PROTOCOL_VERSION:
            raise ValueError(
                "refusing to resume a checkpoint from an incompatible journal protocol"
            )

    run_name = args.run_name or f"journal_v2_mixed_{args.method}_seed{args.seed}"
    trainer = Trainer(
        learning,
        load_config("configs/journal_extension/population_4d12a.yaml"),
        run_name,
        resume=args.resume,
        show_progress=args.progress,
    )
    summary = trainer.train()
    checkpoint_dir = Path(summary["run_directory"]) / "checkpoints"
    hashes = {
        checkpoint.name: sha256_file(checkpoint)
        for checkpoint in sorted(checkpoint_dir.glob("*.pt"))
    }
    write_json(Path(summary["run_directory"]) / "checkpoint_hashes.json", hashes)
    write_json(Path(summary["run_directory"]) / "journal_run_summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
