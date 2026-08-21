"""Train one frozen Reachability-k1 seed sequentially in the foreground."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from scripts.kbs.final_completion_common import (
    BRIDGE_ENV,
    FINAL_ENV,
    REACHABILITY_K1_CONFIG,
    ROOT,
    SMOKE_SEED,
    TRAINING_SEEDS,
    complete_training,
    require_protocol_freeze,
    run_name,
)


def command(phase: str, seed: int, *, smoke: bool = False) -> list[str]:
    """Build one non-detached training command."""
    steps = 16 if smoke else (200_000 if phase == "bridge" else 500_000)
    result = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        str(REACHABILITY_K1_CONFIG),
        "--env-config",
        str(BRIDGE_ENV if phase == "bridge" else FINAL_ENV),
        "--run-name",
        run_name(phase, seed, smoke=smoke),
        "--seed",
        str(seed),
        "--total-steps",
        str(steps),
        "--tensorboard",
        "--progress",
        "--plot-training",
    ]
    if smoke:
        result.extend(["--num-envs", "2", "--overwrite"])
    if phase == "final":
        parent = ROOT / "runs" / run_name("bridge", seed, smoke=smoke)
        result.extend(
            [
                "--initialize-from",
                str(parent / "checkpoints/best_mission.pt"),
                "--transfer-mode",
                "actor_and_critic",
            ]
        )
    return result


def smoke() -> dict[str, object]:
    """Run exactly one PPO update and validate the checkpoint payload."""
    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.learning.checkpointing import load_checkpoint
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.trainer import Trainer

    config = load_training_config(ROOT / REACHABILITY_K1_CONFIG)
    config.seed = SMOKE_SEED
    config.total_environment_steps = 16
    config.num_envs = 2
    config.rollout_steps = 8
    config.num_minibatches = 1
    config.update_epochs = 1
    config.evaluation_interval = 16
    config.evaluation_episodes = 2
    config.checkpoint_interval = 16
    name = run_name("bridge", SMOKE_SEED, smoke=True)
    trainer = Trainer(config, load_config(ROOT / BRIDGE_ENV), name, overwrite=True)
    result = trainer.train()
    checkpoint = ROOT / "runs" / name / "checkpoints/best_mission.pt"
    payload = load_checkpoint(checkpoint, "cpu")
    if payload["learning_config"]["actor_encoder"] != "relation_reachability_topk":
        raise RuntimeError("smoke checkpoint lost the Reachability actor")
    if payload["learning_config"]["graph_top_k"] != 1:
        raise RuntimeError("smoke checkpoint lost the k=1 budget")
    for state in (payload["actor_state_dict"], payload["critic_state_dict"]):
        if not all(value.isfinite().all() for value in state.values()):
            raise RuntimeError("non-finite smoke checkpoint tensor")
    return {"checkpoint": str(checkpoint.relative_to(ROOT)), **result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    require_protocol_freeze()
    if args.smoke:
        if args.seed != SMOKE_SEED:
            parser.error(f"smoke seed must be {SMOKE_SEED}")
        if args.print_only:
            print(json.dumps(command("bridge", args.seed, smoke=True), indent=2))
            return 0
        print(json.dumps(smoke(), indent=2, allow_nan=False))
        return 0
    if args.seed not in TRAINING_SEEDS:
        parser.error("full training seeds are exactly 0, 1, 2, 3, and 4")
    commands = [command(phase, args.seed) for phase in ("bridge", "final")]
    if args.print_only:
        print(json.dumps(commands, indent=2))
        return 0
    for phase, invocation in zip(("bridge", "final"), commands, strict=True):
        if complete_training(phase, args.seed):
            print(f"SKIP complete: {run_name(phase, args.seed)}", flush=True)
            continue
        subprocess.run(invocation, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
