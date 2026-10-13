"""Render one frozen-policy sample episode as MP4 for every evaluation scenario.

Scenarios: the primary fixed-team task, the eight Stage 3 stress tests, and the
eight-defender/40-attacker trained-scale task. The primary task and stress tests
use the 5,000,000-transition DRG-MARL policy for the chosen relation budget; the
trained-scale task uses the policy trained natively at that scale. Each clip
shows trajectories, the relations admitted to each actor, and live outcomes.

These clips are qualitative illustrations of single episodes, not evaluations.

Example (from the repository root)::

    python scripts/generate_scenario_videos.py --budget k1 --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from generate_reviewer_simulation import (  # noqa: E402
    Method,
    _writer,
    render_frame,
    selected_relations,
)

from uav_swarm_defense.config.loader import load_config  # noqa: E402
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv  # noqa: E402
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm  # noqa: E402
from uav_swarm_defense.learning.device import select_device  # noqa: E402
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter  # noqa: E402

BUDGET_LABELS = {"k1": "k=1", "k2": "k=2", "k4": "k=4", "all": "all-valid"}
# (key, title, environment config, scenario seed, checkpoint family)
SCENARIOS = (
    ("primary", "Primary task: 4 defenders / 12 attackers",
     "configs/stage2/fixed_team_multi_wave.yaml", 6200, "long"),
    ("ood_population_3d8a", "Stress test: 3 defenders / 8 attackers",
     "configs/stage3/ood_population_3d8a.yaml", 6300, "long"),
    ("ood_population_5d16a", "Stress test: 5 defenders / 16 attackers",
     "configs/stage3/ood_population_5d16a.yaml", 6300, "long"),
    ("ood_population_6d24a", "Stress test: 6 defenders / 24 attackers",
     "configs/stage3/ood_population_6d24a.yaml", 6300, "long"),
    ("ood_population_8d40a", "Stress test: 8 defenders / 40 attackers",
     "configs/stage3/ood_population_8d40a.yaml", 6300, "long"),
    ("ood_dynamics", "Stress test: dynamics and wave shift",
     "configs/stage3/ood_dynamics.yaml", 6300, "long"),
    ("ood_attacker_strategies", "Stress test: attacker strategy shift",
     "configs/stage3/ood_attacker_strategies.yaml", 6300, "long"),
    ("ood_sector_concentration", "Stress test: sector concentration",
     "configs/stage3/ood_sector_concentration.yaml", 6300, "long"),
    ("ood_staggered_decoys_robustness", "Stress test: observation degradation",
     "configs/stage3/ood_staggered_decoys_robustness.yaml", 6300, "long"),
    ("scale_8d40a", "Trained scale: 8 defenders / 40 attackers",
     "configs/extension_review/scale/environment_8d40a.yaml", 6200, "scale"),
)


def checkpoint_for(family: str, budget: str, seed: int) -> Path:
    run = f"ext_long_{budget}_5m_seed{seed}" if family == "long" else f"ext_scale8x40_{budget}_seed{seed}"
    return ROOT / "runs" / run / "checkpoints" / "best_mission.pt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.no_grad()
def render_scenario(key, title, env_config, scenario_seed, checkpoint, budget, training_seed,
                    output, device, fps, frame_stride, width, height, trail_seconds):
    environment = load_config(ROOT / env_config)
    algorithm, _ = restore_algorithm(checkpoint, device, environment, actor_only=True)
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=scenario_seed)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    method = Method(key, f"{title}  |  DRG-MARL, {BUDGET_LABELS[budget]}", str(checkpoint), "",
                    f"Relation budget {BUDGET_LABELS[budget]}: each defender admits up to "
                    f"{'all' if budget == 'all' else budget[1:]} nearest teammate(s) and attacker(s).")
    dt = float(environment.simulation.dt)
    speed = dt * frame_stride * fps
    trail = max(2, round(trail_seconds / dt))
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    writer = _writer(output, fps)
    histories = ([], [], [])
    dd = ad = None
    frames = 0
    try:
        while env.agents:
            state = env._state
            for history, value in zip(histories, (state.defenders.positions, state.attackers.positions,
                                                  state.attackers.spawned_mask), strict=True):
                history.append(value.copy())
                del history[:-trail]
            flat = adapter.flatten_agents(observations, env.possible_agents)
            dd, ad = selected_relations(algorithm.actor, flat)
            if env.current_step() % frame_stride == 0:
                frame = render_frame(figure, method, env, training_seed, scenario_seed, dd, ad,
                                     *histories, speed, final=False)
                if frames == 0:
                    for _ in range(fps // 2):
                        writer.append_data(frame)
                        frames += 1
                writer.append_data(frame)
                frames += 1
            actions = algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
            actions[~env.active_defender_mask()] = 0
            observations, *_ = env.step({agent: actions[i].astype(np.float32)
                                         for i, agent in enumerate(env.possible_agents)})
        frame = render_frame(figure, method, env, training_seed, scenario_seed, dd, ad,
                             *histories, speed, final=True)
        for _ in range(round(1.5 * fps)):
            writer.append_data(frame)
            frames += 1
        metrics = env.get_metrics()
    finally:
        writer.close()
        plt.close(figure)
        env.close()
    return {"scenario": key, "title": title, "environment": env_config, "scenario_seed": scenario_seed,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha256(checkpoint),
            "video": output.name, "frames": frames, "fps": fps, "playback_speed": speed,
            "interception_rate": float(metrics["interception_rate"]),
            "intercepted": int(env._state.total_interceptions),
            "penetrated": int(env._state.total_penetrations)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", choices=tuple(BUDGET_LABELS), default="k1")
    parser.add_argument("--training-seed", type=int, choices=range(5), default=0)
    parser.add_argument("--scenarios", nargs="*", default=[s[0] for s in SCENARIOS],
                        help="subset of scenario keys to render")
    parser.add_argument("--output-dir", default="outputs/scenario_videos")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--trail-seconds", type=float, default=8.0)
    args = parser.parse_args()
    device = select_device(args.device)
    out = ROOT / args.output_dir / f"drg_marl_{args.budget}_seed{args.training_seed}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for key, title, env_config, scenario_seed, family in SCENARIOS:
        if key not in args.scenarios:
            continue
        checkpoint = checkpoint_for(family, args.budget, args.training_seed)
        if not checkpoint.is_file():
            print(f"SKIP {key}: missing {checkpoint}", flush=True)
            continue
        record = render_scenario(key, title, env_config, scenario_seed, checkpoint, args.budget,
                                 args.training_seed, out / f"{key}.mp4", device, args.fps,
                                 args.frame_stride, args.width, args.height, args.trail_seconds)
        manifest.append(record)
        print(f"DONE {key}: {record['intercepted']} intercepted, {record['penetrated']} penetrated, "
              f"{record['frames']} frames", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(manifest)} videos to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
