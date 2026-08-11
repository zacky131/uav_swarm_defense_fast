"""Train one top-k sensitivity seed through the frozen two-phase curriculum."""

from __future__ import annotations

import argparse
import subprocess
import sys

from scripts.kbs.common import BRIDGE_ENV, FINAL_ENV, ROOT, TOPK_CONDITIONS, complete_run


def run_name(condition: str, phase: str, seed: int) -> str:
    """Return the immutable top-k run name."""
    return f"kbs_topk_{condition}_{phase}_seed{seed}"


def command(condition: str, phase: str, seed: int) -> list[str]:
    """Build one foreground command using the canonical budgets and selection rule."""
    name = run_name(condition, phase, seed)
    result = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        str(TOPK_CONDITIONS[condition]),
        "--env-config",
        str(BRIDGE_ENV if phase == "bridge" else FINAL_ENV),
        "--run-name",
        name,
        "--seed",
        str(seed),
        "--total-steps",
        str(200_000 if phase == "bridge" else 500_000),
        "--tensorboard",
        "--progress",
        "--plot-training",
    ]
    if phase == "final":
        result.extend(
            [
                "--initialize-from",
                str(
                    ROOT
                    / "runs"
                    / run_name(condition, "bridge", seed)
                    / "checkpoints/best_mission.pt"
                ),
                "--transfer-mode",
                "actor_and_critic",
            ]
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=tuple(TOPK_CONDITIONS))
    parser.add_argument("--seed", required=True, type=int, choices=range(5))
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    commands = [command(args.condition, phase, args.seed) for phase in ("bridge", "final")]
    if args.print_only:
        print("\n".join(" ".join(item) for item in commands))
        return 0
    for phase, training_command in zip(("bridge", "final"), commands, strict=True):
        expected = 200_000 if phase == "bridge" else 500_000
        name = run_name(args.condition, phase, args.seed)
        if complete_run(name, expected):
            print(f"SKIP complete: {name}", flush=True)
            continue
        subprocess.run(training_command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
