"""Generate one reproducible animated rollout for every attacker mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.envs.spawning import STRATEGY_IDS
from uav_swarm_defense.evaluation.video import write_video
from uav_swarm_defense.policies.base import create_policy

ATTACKER_MODES = tuple(STRATEGY_IDS)


def config_for_attacker_mode(
    base_config: EnvironmentConfig,
    mode: str,
) -> EnvironmentConfig:
    """Return a validated copy whose every spawn uses ``mode``."""
    if mode not in STRATEGY_IDS:
        raise ValueError(f"unknown attacker mode {mode!r}; choose one of {ATTACKER_MODES}")

    payload = base_config.model_dump(mode="python")
    payload["attackers"]["strategy"] = mode
    for fixed_spawn in payload["spawn"]["fixed"]:
        fixed_spawn["strategy"] = mode
    for wave in payload["spawn"]["waves"]:
        wave["strategy"] = mode
    payload["scenario"]["name"] = f"{base_config.scenario.name}_{mode}"
    return EnvironmentConfig.model_validate(payload)


def run_visualized_episode(
    config: EnvironmentConfig,
    policy_name: str,
    seed: int,
    frame_stride: int,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Run one seeded episode and capture the initial, sampled, and final frames."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be at least one")

    env = UAVSwarmDefenseParallelEnv(config, render_mode="rgb_array")
    policy = create_policy(policy_name)
    try:
        observations, _ = env.reset(seed=seed)
        policy_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        first_frame = env.render()
        if first_frame is None:
            raise RuntimeError("RGB renderer did not return an image")
        frames = [first_frame]
        episode_return = 0.0

        while env.agents:
            actions = policy.act(env, observations, policy_rng)
            observations, rewards, _, _, _ = env.step(actions)
            episode_return += float(np.mean(list(rewards.values())))
            if env.current_step() % frame_stride == 0 or not env.agents:
                frame = env.render()
                if frame is None:
                    raise RuntimeError("RGB renderer did not return an image")
                frames.append(frame)

        metrics = env.get_metrics()
        metrics.update(
            {
                "deterministic_policy_return": episode_return,
                "episode_seed": seed,
                "simulation_steps": env.current_step(),
            }
        )
        return frames, metrics
    finally:
        env.close()


def _sample_markdown(manifest: dict[str, Any]) -> str:
    lines = [
        "# Attacker-mode simulation samples",
        "",
        (
            f"One episode per attacker mode with seed `{manifest['seed']}`, "
            f"policy `{manifest['policy']}`, and base config `{manifest['base_config']}`."
        ),
        "",
        "| Attacker mode | Interceptions | Penetrations | GIF |",
        "|---|---:|---:|---|",
    ]
    for mode, sample in manifest["samples"].items():
        metrics = sample["metrics"]
        lines.append(
            f"| `{mode}` | {metrics['interceptions']} | {metrics['penetrations']} "
            f"| [{sample['gif']}]({sample['gif']}) |"
        )
    for mode, sample in manifest["samples"].items():
        lines.extend(["", f"## {mode}", "", f"![{mode}]({sample['gif']})"])
    return "\n".join(lines) + "\n"


def generate_samples(
    base_config: EnvironmentConfig,
    base_config_label: str,
    output_dir: Path,
    modes: list[str],
    policy_name: str,
    seed: int,
    fps: int,
    frame_stride: int,
    overwrite: bool,
) -> dict[str, Any]:
    """Generate GIFs, resolved configs, a metrics manifest, and a visual index."""
    if fps < 1:
        raise ValueError("fps must be at least one")
    unknown = sorted(set(modes) - set(ATTACKER_MODES))
    if unknown:
        raise ValueError(f"unknown attacker mode(s) {unknown}; choose from {ATTACKER_MODES}")
    if len(set(modes)) != len(modes):
        raise ValueError("attacker modes must be unique")

    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [output_dir / "manifest.json", output_dir / "README.md"]
    targets.extend(output_dir / f"{mode}.gif" for mode in modes)
    targets.extend(output_dir / f"{mode}.resolved.json" for mode in modes)
    existing = [path for path in targets if path.exists()]
    if existing and not overwrite:
        rendered = ", ".join(str(path) for path in existing)
        raise FileExistsError(f"refusing to overwrite existing sample output(s): {rendered}")

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "base_config": base_config_label,
        "policy": policy_name,
        "seed": seed,
        "fps": fps,
        "frame_stride": frame_stride,
        "samples": {},
    }
    for mode in modes:
        print(f"Generating {mode} sample ...", flush=True)
        mode_config = config_for_attacker_mode(base_config, mode)
        config_path = output_dir / f"{mode}.resolved.json"
        gif_path = output_dir / f"{mode}.gif"
        frames, metrics = run_visualized_episode(
            mode_config,
            policy_name=policy_name,
            seed=seed,
            frame_stride=frame_stride,
        )
        write_video(frames, gif_path, fps=fps)
        mode_config.save_resolved(config_path)
        manifest["samples"][mode] = {
            "gif": gif_path.name,
            "resolved_config": config_path.name,
            "frames": len(frames),
            "metrics": metrics,
        }
        print(
            f"  saved {gif_path} ({len(frames)} frames, "
            f"{metrics['simulation_steps']} simulation steps)",
            flush=True,
        )

    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "README.md").write_text(_sample_markdown(manifest), encoding="utf-8")
    return manifest


def main() -> int:
    """Parse command-line arguments and generate one GIF per requested mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/stage2/fixed_team_multi_wave.yaml",
        help="base environment config; all spawn strategies are replaced per sample",
    )
    parser.add_argument("--output-dir", default="outputs/attacker_mode_samples")
    parser.add_argument("--policy", default="assignment")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=3,
        help="capture one frame every N simulator steps (initial/final frames are always kept)",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=ATTACKER_MODES,
        default=list(ATTACKER_MODES),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = generate_samples(
        base_config=load_config(args.config),
        base_config_label=args.config,
        output_dir=Path(args.output_dir),
        modes=args.modes,
        policy_name=args.policy,
        seed=args.seed,
        fps=args.fps,
        frame_stride=args.frame_stride,
        overwrite=args.overwrite,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    print(f"Saved attacker-mode sample index to {Path(args.output_dir) / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
