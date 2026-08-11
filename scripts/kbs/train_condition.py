"""Train one missing KBS condition through the canonical two-phase curriculum."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from scripts.kbs.common import BRIDGE_ENV, CONDITIONS, FINAL_ENV, ROOT, complete_run, run_name


def _smoke(condition: str, seed: int, overwrite: bool) -> None:
    """Run one tiny in-process training check without changing the canonical config."""
    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.trainer import Trainer

    config = load_training_config(ROOT / CONDITIONS[condition])
    config.seed = seed
    config.total_environment_steps = 16
    config.num_envs = 2
    config.rollout_steps = 8
    config.num_minibatches = 1
    config.update_epochs = 1
    config.evaluation_interval = 16
    config.evaluation_episodes = 2
    config.checkpoint_interval = 16
    config.tensorboard = True
    trainer = Trainer(
        config,
        load_config(ROOT / BRIDGE_ENV),
        f"smoke_kbs_{condition}_bridge_seed{seed}",
        overwrite=overwrite,
        show_progress=True,
    )
    print(json.dumps(trainer.train(), indent=2, allow_nan=False))


def command(
    condition: str,
    phase: str,
    seed: int,
    *,
    smoke: bool = False,
    overwrite: bool = False,
) -> list[str]:
    """Build one foreground training command."""
    steps = 16 if smoke else (200_000 if phase == "bridge" else 500_000)
    environment = BRIDGE_ENV if phase == "bridge" else FINAL_ENV
    name = (
        f"smoke_kbs_{condition}_{phase}_seed{seed}" if smoke else run_name(condition, phase, seed)
    )
    result = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        str(CONDITIONS[condition]),
        "--env-config",
        str(environment),
        "--run-name",
        name,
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
        parent_name = (
            f"smoke_kbs_{condition}_bridge_seed{seed}"
            if smoke
            else run_name(condition, "bridge", seed)
        )
        result.extend(
            [
                "--initialize-from",
                str(ROOT / "runs" / parent_name / "checkpoints" / "best_mission.pt"),
                "--transfer-mode",
                "actor_and_critic",
            ]
        )
    if overwrite:
        result.append("--overwrite")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=tuple(CONDITIONS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-smoke", action="store_true")
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        if args.print_only:
            print(
                json.dumps(
                    [command(args.condition, "bridge", args.seed, smoke=True)], indent=2
                )
            )
            return 0
        _smoke(args.condition, args.seed, args.overwrite_smoke)
        return 0
    else:
        if args.seed not in range(5):
            parser.error("canonical training seeds are exactly 0, 1, 2, 3, and 4")
        phases = ("bridge", "final")
    commands = [
        command(
            args.condition,
            phase,
            args.seed,
            smoke=args.smoke,
            overwrite=args.overwrite_smoke,
        )
        for phase in phases
    ]
    if args.print_only:
        print(json.dumps(commands, indent=2))
        return 0
    for phase, training_command in zip(phases, commands, strict=True):
        expected = 200_000 if phase == "bridge" else 500_000
        name = run_name(args.condition, phase, args.seed)
        if not args.smoke and complete_run(name, expected):
            print(f"SKIP complete: {name}", flush=True)
            continue
        subprocess.run(training_command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
