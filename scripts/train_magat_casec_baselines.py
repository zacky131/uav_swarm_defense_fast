#!/usr/bin/env python
"""Train one MAGAT/CASEC seed through the frozen Stage 3 curriculum."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "magat": "configs/baselines/magat_inspired_ppo.yaml",
    "casec": "configs/baselines/casec_inspired_sparse_ppo.yaml",
}
BRIDGE_ENV = "configs/stage2/fixed_layout_mixed_curriculum.yaml"
FINAL_ENV = "configs/stage2/fixed_team_multi_wave.yaml"


def _complete(run_name: str, steps: int) -> bool:
    run = REPOSITORY_ROOT / "runs" / run_name
    if not run.exists():
        return False
    required = (
        run / "manifest.json",
        run / "training_metrics.csv",
        run / "evaluation_metrics.csv",
        run / "checkpoints" / "best_mission.pt",
        run / "checkpoints" / "latest.pt",
    )
    if not all(path.is_file() and path.stat().st_size for path in required):
        raise RuntimeError(f"refusing incomplete run directory: {run}")
    lines = (run / "training_metrics.csv").read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or int(lines[-1].split(",", 1)[0]) != steps:
        raise RuntimeError(f"{run} does not end at exactly {steps} transitions")
    return True


def _train_command(
    config: str,
    environment: str,
    run_name: str,
    seed: int,
    steps: int,
    parent: Path | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.train",
        "--learning-config",
        config,
        "--env-config",
        environment,
        "--run-name",
        run_name,
        "--seed",
        str(seed),
        "--total-steps",
        str(steps),
        "--tensorboard",
        "--progress",
        "--plot-training",
    ]
    if parent is not None:
        command.extend(["--initialize-from", str(parent), "--transfer-mode", "actor_and_critic"])
    return command


def _run_full(method: str, seed: int) -> None:
    config = METHODS[method]
    bridge = f"stage3_{method}_inspired_phaseb_seed{seed}"
    final = f"stage3_{method}_inspired_final_seed{seed}"
    if not _complete(bridge, 200_000):
        subprocess.run(
            _train_command(config, BRIDGE_ENV, bridge, seed, 200_000),
            cwd=REPOSITORY_ROOT,
            check=True,
        )
    parent = REPOSITORY_ROOT / "runs" / bridge / "checkpoints" / "best_mission.pt"
    if not _complete(final, 500_000):
        subprocess.run(
            _train_command(config, FINAL_ENV, final, seed, 500_000, parent),
            cwd=REPOSITORY_ROOT,
            check=True,
        )


def _run_smoke(method: str, seed: int, overwrite: bool) -> None:
    sys.path.insert(0, str(REPOSITORY_ROOT / "src"))
    from uav_swarm_defense.config.loader import load_config
    from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
    from uav_swarm_defense.learning.config import load_training_config
    from uav_swarm_defense.learning.device import select_device
    from uav_swarm_defense.learning.trainer import Trainer

    config = load_training_config(REPOSITORY_ROOT / METHODS[method])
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
    run_name = f"smoke_{method}_inspired_seed{seed}"
    trainer = Trainer(
        config,
        load_config(REPOSITORY_ROOT / BRIDGE_ENV),
        run_name,
        overwrite=overwrite,
        show_progress=True,
    )
    summary = trainer.train()
    checkpoint = REPOSITORY_ROOT / "runs" / run_name / "checkpoints" / "best_mission.pt"
    output = REPOSITORY_ROOT / "reports" / "magat_casec_comparison" / "smoke" / method
    rows, evaluation = evaluate_checkpoint(
        checkpoint,
        load_config(REPOSITORY_ROOT / BRIDGE_ENV),
        [6100, 6101],
        output,
        select_device(config.device),
    )
    if len(rows) != 2 or not all(
        float(row["interception_rate"]) == float(row["interception_rate"]) for row in rows
    ):
        raise FloatingPointError("smoke evaluation produced incomplete or non-finite metrics")
    print(json.dumps({"training": summary, "evaluation": evaluation}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=tuple(METHODS))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--overwrite-smoke", action="store_true")
    args = parser.parse_args()
    if not args.smoke and args.seed not in range(5):
        parser.error("full training is frozen to seeds 0, 1, 2, 3, and 4")
    if args.smoke:
        _run_smoke(args.method, args.seed, args.overwrite_smoke)
    else:
        _run_full(args.method, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
