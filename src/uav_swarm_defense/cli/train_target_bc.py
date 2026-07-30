"""Train a Stage 4B target-only actor from reproducible demonstrations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from uav_swarm_defense.hierarchy.behavior_cloning import (
    BehaviorCloningConfig,
    behavior_clone_checkpoint,
    evaluate_behavior_clone,
    train_behavior_clone,
)
from uav_swarm_defense.hierarchy.demonstrations import AssignmentDemonstrations
from uav_swarm_defense.hierarchy.target_actor import TargetOnlyActor
from uav_swarm_defense.hierarchy.target_dataset import episode_disjoint_split
from uav_swarm_defense.learning.device import select_device


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_directory = Path("runs") / args.run_name
    if run_directory.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_directory}")
    dataset_directory = Path(args.dataset)
    demonstrations = AssignmentDemonstrations.load(dataset_directory / "dataset.npz")
    manifest = json.loads((dataset_directory / "manifest.json").read_text(encoding="utf-8"))
    raw_config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    max_defenders = int(raw_config.pop("max_defenders"))
    max_attackers = int(raw_config.pop("max_attackers"))
    validation_fraction = float(raw_config.pop("validation_fraction", 0.2))
    split_seed = int(raw_config.pop("split_seed", 0))
    config = BehaviorCloningConfig(**raw_config)
    if demonstrations.target_masks.shape[1] != max_attackers + 1:
        raise ValueError("configured attacker capacity does not match dataset")
    training, validation = episode_disjoint_split(
        demonstrations,
        validation_fraction,
        split_seed,
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = select_device(args.device)
    actor = TargetOnlyActor(
        max_defenders,
        max_attackers,
        config.embedding_dim,
        config.no_target_bias,
    )
    _, history, validation_metrics = train_behavior_clone(
        actor,
        demonstrations,
        training,
        validation,
        config,
        args.seed,
        device,
    )
    full_metrics = evaluate_behavior_clone(
        actor,
        demonstrations,
        np.arange(demonstrations.observations.shape[0]),
        device,
    )
    run_directory.mkdir(parents=True)
    checkpoint_directory = run_directory / "checkpoints"
    checkpoint_directory.mkdir()
    checkpoint = behavior_clone_checkpoint(
        actor,
        config,
        args.seed,
        str(manifest["dataset_content_sha256"]),
        validation_metrics,
    )
    torch.save(checkpoint, checkpoint_directory / "best.pt")
    summary = {
        "seed": args.seed,
        "dataset": str(dataset_directory),
        "dataset_content_sha256": manifest["dataset_content_sha256"],
        "training_rows": int(training.size),
        "validation_rows": int(validation.size),
        "training_episode_seeds": sorted(
            int(value) for value in np.unique(demonstrations.episode_seeds[training])
        ),
        "validation_episode_seeds": sorted(
            int(value) for value in np.unique(demonstrations.episode_seeds[validation])
        ),
        "validation": validation_metrics,
        "full_dataset": full_metrics,
    }
    (run_directory / "training_history.json").write_text(
        json.dumps(history, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_directory / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
