# Reachability-Aware UAV Swarm Defense

This Stage 1 package provides a fast, reproducible PettingZoo Parallel
environment for multi-wave defense of the vertical line `x = 0`. Attackers
spawn at positive `x`; active defenders intercept them within a configurable
capture radius before they penetrate the protected line. It is an environment
and baseline suite—not a MAPPO or MPC implementation.

## Install and validate

Use the existing Conda environment. The setup script preserves its PyTorch
installation:

```bash
cd uav_swarm_defense_fast
bash scripts/setup_zacks.sh
conda run -n zacks python -m uav_swarm_defense.cli.validate_env \
  --config configs/easy_debug.yaml
```

Inspect stable spaces and graph dimensions:

```bash
conda run -n zacks python -m uav_swarm_defense.cli.inspect_spaces \
  --config configs/default.yaml
```

## Rollouts

Random and heuristic rollouts save the resolved configuration, per-episode
CSV, and aggregate JSON:

```bash
conda run -n zacks python -m uav_swarm_defense.cli.rollout \
  --config configs/multi_wave.yaml --policy random --episodes 2 \
  --seed 42 --output outputs/random

conda run -n zacks python -m uav_swarm_defense.cli.rollout \
  --config configs/multi_wave.yaml --policy reachability_greedy --episodes 5 \
  --seed 42 --output outputs/reachability
```

Available policies are `random`, `nearest_attacker`,
`earliest_penetration`, `reachability_greedy`, and `assignment`.

## API

```python
import numpy as np
from uav_swarm_defense import UAVSwarmDefenseParallelEnv

env = UAVSwarmDefenseParallelEnv("configs/easy_debug.yaml")
observations, infos = env.reset(seed=42)
while env.agents:
    actions = {agent: np.zeros(2, np.float32) for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
print(env.get_metrics())
```

Each local observation is a fixed Gymnasium `Dict` containing 14 ego features,
`[max_defenders, 12]` defender features, `[max_attackers, 14]` attacker
features, entity masks, a target-action mask, and a six-value base summary.
Unseen attackers remain zero-masked. `env.state()` is a deterministic,
noise-free flat CTDE state.

The motion action is `[acceleration, turn_rate]` in `[-1, 1]^2`. The optional
hybrid profile adds deployment (`maintain`, `activate`,
`deactivate_in_place`) and a stable attacker target slot. Invalid inactive
target selections are safely converted to no-target and reported in `info`.
`deactivate_in_place` immediately makes a defender inactive at its current
location; it is not a physical return-to-base maneuver. A future stage may add
a flight-state machine for physical recovery. Stage 2 learning configurations
disable deployment decisions entirely.

The default shared reward is the signed sum of interception, penetration,
time, active-resource, energy, collision, boundary, and invalid-action
components. Every component is included in `info["reward_components"]`.
Reachability is not a dense default reward.

## Stage 2 learning baselines

PyTorch is an externally managed prerequisite and is deliberately absent from
installable dependency groups. With the project installed in the existing
`zacks` environment, run a short baseline with:

```bash
conda run -n zacks python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/mappo_smoke.yaml \
  --env-config configs/stage2/easy_motion.yaml \
  --run-name mappo_smoke_seed42
```

Stage 2 provides parameter-shared IPPO and MAPPO. Actors use local flattened
observations; only MAPPO's critic receives centralized state plus local ego
features. Training artifacts are written below `runs/` and intentionally
excluded from Git.

Stage 2.6 requires disjoint validation and final-test seed files. Validation
seeds select checkpoints during training; final-test seeds are only consumed
by explicit evaluation commands. A run name is also single-use: training
refuses to append to an existing run directory unless `--resume` or the
explicitly destructive `--overwrite` flag is supplied.

## Configuration and reproducibility

`configs/default.yaml` contains every physical and experimental default.
Scenario YAML files recursively override it and are validated by strict
Pydantic models. Unknown or physically invalid fields fail early. All
randomness comes from independent NumPy generator streams derived from the
reset seed. Use `uav_swarm_defense.cli.generate_scenarios` to export stable
initial states and spawn schedules for paired evaluation.

Included scenarios cover deterministic debugging, multi-wave training,
saturation, coordinated splitting, noisy partial observation, and a larger
zero-shot population. See [scenario_catalog.md](docs/scenario_catalog.md).

## Rendering and metrics

Construct the environment with `render_mode="rgb_array"` for an RGB frame or
`render_mode="human"` for an interactive Matplotlib view. Headless mode never
imports Matplotlib. Optional videos can be assembled from RGB frames using the
`video` dependency group.

Mission, resource, coordination, communication, safety, and computational
metrics are available through `env.get_metrics()` and are JSON serializable.

## Extension points

Add a scripted attacker by implementing the `AttackerStrategy` protocol and
registering it in `attackers/registry.py`; the complete procedure is in
[adding_attacker_strategy.md](docs/adding_attacker_strategy.md). Future graph
MAPPO can consume structured observations, `env.state()`, and `env.graph()`.
Future MPC can replace `KinematicGuidanceController` through the same
controller protocol without changing physics.

Known limitations: planar kinematics, approximate reachability, scripted
communication, point/threshold event geometry, and Matplotlib rendering.
Stage 1 intentionally excludes training, learned communication, exact
differential-game solutions, acados, ROS, PX4, Gazebo, 6-DoF physics, and
hardware interfaces.
