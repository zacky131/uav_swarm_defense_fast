"""Train one final KBS mechanism-ablation seed in the foreground."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from scripts.kbs.common import BRIDGE_ENV, FINAL_ENV, ROOT, complete_run
from scripts.kbs.final_mechanism_ablations_common import (
    METHODS,
    SMOKE_SEED,
    TRAINING_SEEDS,
    complete_training,
    require_protocol_freeze,
    run_name,
)


def command(
    method: str,
    phase: str,
    seed: int,
    *,
    smoke: bool = False,
    overwrite_smoke: bool = False,
) -> list[str]:
    """Build one foreground command under the frozen two-phase protocol."""
    definition = METHODS[method]
    steps = 16 if smoke else (200_000 if phase == "bridge" else 500_000)
    result = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        str(definition.config),
        "--env-config",
        str(BRIDGE_ENV if phase == "bridge" else FINAL_ENV),
        "--run-name",
        run_name(method, phase, seed, smoke=smoke),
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
        if overwrite_smoke:
            result.append("--overwrite")
    if phase == "final":
        parent = run_name(method, "bridge", seed, smoke=smoke)
        result.extend(
            [
                "--initialize-from",
                str(ROOT / "runs" / parent / "checkpoints/best_mission.pt"),
                "--transfer-mode",
                "actor_and_critic",
            ]
        )
    return result


def _smoke(method: str, overwrite: bool) -> dict[str, object]:
    """Run one PPO update and verify the resulting checkpoint round trip."""
    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.learning.checkpointing import load_checkpoint
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.trainer import Trainer

    definition = METHODS[method]
    config = load_training_config(ROOT / definition.config)
    config.seed = SMOKE_SEED
    config.total_environment_steps = 16
    config.num_envs = 2
    config.rollout_steps = 8
    config.num_minibatches = 1
    config.update_epochs = 1
    config.evaluation_interval = 16
    config.evaluation_episodes = 2
    config.checkpoint_interval = 16
    run = run_name(method, "bridge", SMOKE_SEED, smoke=True)
    source = ROOT / "runs" / run / "checkpoints/best_mission.pt"
    if not overwrite and complete_run(run, 16):
        payload = load_checkpoint(source, "cpu")
        if payload["learning_config"]["actor_encoder"] != definition.actor_encoder:
            raise RuntimeError("completed smoke checkpoint has the wrong actor definition")
        return {
            "status": "skipped_complete",
            "method": method,
            "checkpoint": str(source.relative_to(ROOT)),
            "global_step": int(payload["global_step"]),
        }
    trainer = Trainer(
        config,
        load_config(ROOT / BRIDGE_ENV),
        run,
        overwrite=overwrite,
        show_progress=True,
    )
    result = trainer.train()
    payload = load_checkpoint(source, "cpu")
    if payload["learning_config"]["actor_encoder"] != definition.actor_encoder:
        raise RuntimeError("smoke checkpoint lost the frozen actor definition")
    if payload["learning_config"]["graph_top_k"] != 1:
        raise RuntimeError("smoke checkpoint lost the k=1 relation budget")
    return {"method": method, "checkpoint": str(source.relative_to(ROOT)), **result}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=tuple(METHODS))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-smoke", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        if args.seed != SMOKE_SEED:
            parser.error(f"the diagnostic smoke seed is fixed at {SMOKE_SEED}")
    elif args.seed not in TRAINING_SEEDS:
        parser.error("full training seeds are exactly 0, 1, 2, 3, and 4")
    require_protocol_freeze()
    if args.smoke:
        if args.print_only:
            print(json.dumps(command(args.method, "bridge", args.seed, smoke=True), indent=2))
            return 0
        print(json.dumps(_smoke(args.method, args.overwrite_smoke), indent=2, allow_nan=False))
        return 0
    commands = [command(args.method, phase, args.seed) for phase in ("bridge", "final")]
    if args.print_only:
        print(json.dumps(commands, indent=2))
        return 0
    for phase, training_command in zip(("bridge", "final"), commands, strict=True):
        if complete_training(args.method, phase, args.seed):
            print(f"SKIP complete: {run_name(args.method, phase, args.seed)}", flush=True)
            continue
        subprocess.run(training_command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
