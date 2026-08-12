"""Freeze and evaluate strict-local k=1 checkpoints on existing protocols."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from scripts.kbs.common import (
    COMMON_TEST_SEEDS,
    OOD_SEEDS,
    ROOT,
    load_seeds,
)
from scripts.kbs.final_strengthening_common import CONFIRMATORY_SEEDS, sha256
from scripts.kbs.final_two_issues_common import (
    OUTPUT_ROOT,
    STRICT_CHECKPOINT_FREEZE_JSON,
    STRICT_FINAL_ENV,
    STRICT_PROTOCOL_JSON,
    all_ood_configs,
    complete_or_absent,
    decode_row,
    require_hash_freeze,
    strict_checkpoint,
    strict_environment,
)
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.paired_evaluation import write_paired_policy_outputs
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.device import select_device


def _freeze_checkpoints() -> dict[str, Any]:
    target = ROOT / STRICT_CHECKPOINT_FREEZE_JSON
    if target.is_file():
        return require_hash_freeze(
            STRICT_CHECKPOINT_FREEZE_JSON,
            {"relation_budget": 1, "training_seeds": list(range(5))},
        )
    records = []
    for seed in range(5):
        checkpoint = strict_checkpoint(seed)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"strict-local training is incomplete: {checkpoint}")
        payload = load_checkpoint(checkpoint, "cpu")
        learning = payload["learning_config"]
        environment = payload["environment_config"]
        if learning["graph_top_k"] != 1 or learning["actor_encoder"] != "relation_distance":
            raise RuntimeError(f"checkpoint is not the frozen k=1 relation actor: {checkpoint}")
        if not environment["observation"]["strict_local_actor"]:
            raise RuntimeError(f"checkpoint is not strict-local: {checkpoint}")
        records.append(
            {
                "seed": seed,
                "path": str(checkpoint.relative_to(ROOT)),
                "sha256": sha256(checkpoint),
                "actor_parameters": sum(
                    int(value.numel()) for value in payload["actor_state_dict"].values()
                ),
            }
        )
    result = {
        "relation_budget": 1,
        "training_seeds": list(range(5)),
        "checkpoints": records,
        "files": [{"path": row["path"], "sha256": row["sha256"]} for row in records],
    }
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def _evaluate_partition(partition: str, device_name: str) -> int:
    configurations: tuple[tuple[str, Path, Path], ...]
    if partition == "common":
        configurations = (("common", STRICT_FINAL_ENV, COMMON_TEST_SEEDS),)
    elif partition == "confirmatory":
        configurations = (("confirmatory", STRICT_FINAL_ENV, CONFIRMATORY_SEEDS),)
    else:
        configurations = tuple(
            (
                config_name,
                Path("configs/stage3") / f"{config_name}.yaml",
                OOD_SEEDS,
            )
            for config_name in all_ood_configs()
        )
    device = select_device(device_name)
    completed = 0
    for label, environment_path, seed_path in configurations:
        environment = strict_environment(environment_path)
        episode_seeds = load_seeds(seed_path)
        output = OUTPUT_ROOT / "strict_local" / label
        combined: list[dict[str, Any]] = []
        for training_seed in range(5):
            target = output / f"strict_local_seed{training_seed}"
            rows = complete_or_absent(target, episode_seeds)
            if rows is None:
                print(f"EVALUATE strict-local {label}: seed {training_seed}", flush=True)
                rows, _ = evaluate_checkpoint(
                    strict_checkpoint(training_seed),
                    environment,
                    episode_seeds,
                    target,
                    device,
                )
            else:
                print(f"SKIP complete strict-local {label}: seed {training_seed}", flush=True)
                rows = [decode_row(row) for row in rows]
            combined.extend(
                {
                    "policy": f"strict_local_seed{training_seed}",
                    "training_seed": training_seed,
                    "condition": label,
                    **row,
                }
                for row in rows
            )
            completed += 1
        write_paired_policy_outputs(combined, output)
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("partition", choices=("common", "confirmatory", "ood"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    require_hash_freeze(
        STRICT_PROTOCOL_JSON,
        {"relation_budget": 1, "training_seeds": list(range(5))},
    )
    freeze = _freeze_checkpoints()
    completed = _evaluate_partition(args.partition, args.device)
    print(
        json.dumps(
            {
                "status": "complete",
                "partition": args.partition,
                "evaluation_units": completed,
                "checkpoint_freeze": str(STRICT_CHECKPOINT_FREEZE_JSON),
                "actor_parameters": freeze["checkpoints"][0]["actor_parameters"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
