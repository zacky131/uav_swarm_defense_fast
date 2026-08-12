"""Train one strict-local k=1 seed through the frozen two-phase curriculum."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from scripts.kbs.common import ROOT, complete_run
from scripts.kbs.final_two_issues_common import (
    STRICT_BRIDGE_ENV,
    STRICT_CONFIG,
    STRICT_FINAL_ENV,
    STRICT_PROTOCOL_JSON,
    require_hash_freeze,
    strict_run_name,
)


def command(seed: int, phase: str, *, smoke: bool = False, overwrite: bool = False) -> list[str]:
    """Build one foreground strict-local command."""
    if phase not in {"bridge", "final"}:
        raise ValueError(f"unknown phase {phase}")
    steps = 16 if smoke else (200_000 if phase == "bridge" else 500_000)
    run = f"smoke_{strict_run_name(phase, seed)}" if smoke else strict_run_name(phase, seed)
    result = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        str(STRICT_CONFIG),
        "--env-config",
        str(STRICT_BRIDGE_ENV if phase == "bridge" else STRICT_FINAL_ENV),
        "--run-name",
        run,
        "--seed",
        str(seed),
        "--total-steps",
        str(steps),
        "--tensorboard",
        "--progress",
        "--plot-training",
    ]
    if smoke:
        result.extend(["--num-envs", "2"])
    if phase == "final":
        parent = (
            f"smoke_{strict_run_name('bridge', seed)}" if smoke else strict_run_name("bridge", seed)
        )
        result.extend(
            [
                "--initialize-from",
                str(ROOT / "runs" / parent / "checkpoints/best_mission.pt"),
                "--transfer-mode",
                "actor_and_critic",
            ]
        )
    if overwrite:
        result.append("--overwrite")
    return result


def _smoke(seed: int, overwrite: bool) -> None:
    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.learning.checkpointing import load_checkpoint
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.trainer import Trainer

    config = load_training_config(ROOT / STRICT_CONFIG)
    config.seed = seed
    config.total_environment_steps = 16
    config.num_envs = 2
    config.rollout_steps = 8
    config.num_minibatches = 1
    config.update_epochs = 1
    config.evaluation_interval = 16
    config.evaluation_episodes = 2
    config.checkpoint_interval = 16
    run = f"smoke_{strict_run_name('bridge', seed)}"
    trainer = Trainer(
        config,
        load_config(ROOT / STRICT_BRIDGE_ENV),
        run,
        overwrite=overwrite,
        show_progress=True,
    )
    result = trainer.train()
    checkpoint = ROOT / "runs" / run / "checkpoints/best_mission.pt"
    payload = load_checkpoint(checkpoint, "cpu")
    if payload["learning_config"]["graph_top_k"] != 1:
        raise RuntimeError("strict-local smoke checkpoint did not preserve k=1")
    if not payload["environment_config"]["observation"]["strict_local_actor"]:
        raise RuntimeError("strict-local smoke checkpoint lost the actor-interface flag")
    print(json.dumps(result, indent=2, allow_nan=False))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-smoke", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.seed not in range(5):
        parser.error("strict-local training seeds are exactly 0, 1, 2, 3, and 4")
    require_hash_freeze(
        STRICT_PROTOCOL_JSON,
        {"relation_budget": 1, "training_seeds": list(range(5))},
    )
    if args.smoke:
        if args.print_only:
            print(json.dumps(command(args.seed, "bridge", smoke=True), indent=2))
            return 0
        _smoke(args.seed, args.overwrite_smoke)
        return 0
    commands = [command(args.seed, phase) for phase in ("bridge", "final")]
    if args.print_only:
        print(json.dumps(commands, indent=2))
        return 0
    for phase, training_command in zip(("bridge", "final"), commands, strict=True):
        expected = 200_000 if phase == "bridge" else 500_000
        run = strict_run_name(phase, args.seed)
        if complete_run(run, expected):
            print(f"SKIP complete: {run}", flush=True)
            continue
        subprocess.run(training_command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
