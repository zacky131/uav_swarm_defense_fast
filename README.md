# Reachability-Aware UAV Swarm Defense

This package provides a fast, reproducible PettingZoo Parallel
environment for multi-wave defense of the vertical line `x = 0`. Attackers
spawn at positive `x`; active defenders intercept them within a configurable
capture radius before they penetrate the protected line. It includes flat,
structured-set, and graph-encoded IPPO/MAPPO baselines, plus experimental CBF
and short-horizon MPC safety filters.

For the complete command-by-command training, evaluation, graph, table, and
paper reproduction, see
[`README_FULL_REPRODUCTION.md`](README_FULL_REPRODUCTION.md). For a paper-only
rebuild from existing frozen outputs, see [`paper/README.md`](paper/README.md).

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
features, entity masks, and a six-value base summary. Hidden or packet-dropped
entities remain zero-masked, and actor-side derived features use only observed
tracks. `env.state()` is a deterministic, noise-free CTDE state available only
to centralized critics.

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
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/mappo_smoke.yaml \
  --env-config configs/stage2/easy_motion.yaml \
  --run-name mappo_smoke_seed42 \
  --progress --tensorboard --plot-training
```

`--progress` streams PPO and validation metrics, `--tensorboard` writes events
under `runs/RUN/tensorboard/`, and `--plot-training` writes a PNG/PDF dashboard
under `runs/RUN/reports/`. Launch TensorBoard separately with:

```bash
conda run --no-capture-output -n zacks tensorboard --logdir runs --port 6006
```

Stage 2.7 provides parameter-shared IPPO and MAPPO with transfer-compatible
fixed-layout curricula. Actors use local flattened observations. MAPPO offers
controlled centralized-critic variants; the selected baseline uses one shared
team value because rewards are shared. Training artifacts are written below
`runs/` and intentionally excluded from Git.

Stage 2.6 requires disjoint validation and final-test seed files. Validation
seeds select checkpoints during training; final-test seeds are only consumed
by explicit evaluation commands. A run name is also single-use: training
refuses to append to an existing run directory unless `--resume` or the
explicitly destructive `--overwrite` flag is supplied.

Inspect the bridge/final structural contract and start a transfer phase with:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.inspect_learning_layout \
  --env-config configs/stage2/fixed_layout_curriculum.yaml

conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/mappo_fixed_team_long.yaml \
  --env-config configs/stage2/fixed_team_multi_wave.yaml \
  --run-name mappo_fixed_full_transfer_seed0 --seed 0 \
  --initialize-from runs/mappo_bridge_seed0/checkpoints/best_mission.pt \
  --transfer-mode actor_and_critic \
  --progress --tensorboard --plot-training
```

Transfer modes are `actor_only` and `actor_and_critic`; omit both transfer
arguments for scratch training. Transfer starts a new run, verifies structural,
action, algorithm, and critic compatibility, resets optimizers and PPO schedule
counters, and records the parent checkpoint SHA-256. It is intentionally
different from `--resume`, which restores an interrupted run exactly.

Validation selects both `best_mission.pt` and diagnostic
`best_interception.pt`; the mission score penalizes raw penetrations and
collisions with configurable weights. The sealed Stage 2.7 freeze seeds are
never loaded by the trainer and are used only by explicit deterministic
evaluation.

## Stage 3 structured and graph baselines

Stage 3 keeps the Stage 2.7 PPO, GAE, masking, scheduling, and transfer
implementation fixed while replacing the actor encoder with DeepSets,
relation-message, attention, or observed-reachability relation encoders. A
capacity-independent graph team critic is available as a controlled CTDE
ablation. Sparse edges are deterministic policy-side computation and are not
described as learned communication.

Run and inspect a reachability actor with:

```bash
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/stage3_reachability_graph.yaml \
  --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
  --run-name stage3_reachability_phaseb_seed0 --seed 0 \
  --progress --tensorboard --plot-training

conda run -n zacks python -m uav_swarm_defense.cli.inspect_graph_checkpoint \
  runs/stage3_reachability_phaseb_seed0/checkpoints/best_mission.pt
```

Graph actor checkpoints declare node/edge feature dimensions, relation names,
normalization, embedding sizes, pruning, and action schema. Their deployed
actors can be evaluated at different entity capacities when that feature
schema remains compatible. Flat Stage 2 checkpoints continue to require exact
layout equality.

Stage 3 safety reporting separates collision-start events, persistent
pair-steps, and contact time; boundary entries are likewise distinct from
occupied steps. New checkpoints maximize validation interception subject to
explicit collision- and boundary-contact limits. CPU/CUDA actor and critic
latency can be reproduced with:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.benchmark_policy_inference \
  RUN/checkpoints/best_mission.pt --iterations 200 --cpu-threads 1 \
  --output outputs/stage3/inference/RUN.json
```

The controlled screen, actor/critic ablation, sealed comparison,
generalization matrix, sparsity intervention, and isolated benchmark are
documented in the corresponding `reports/stage3_*.md` files. The implementation
report separates engineering, in-distribution, OOD, safety, computational, and
negative results.

## Stage 4 safety, hierarchy, and packed execution

Stage 4 confirms the distance-relation actor as the stable primary controller.
The graph-team critic did not improve it reliably, and observed/oracle
reachability diagnostics did not justify retaining reachability in the primary
method. Reward penalties and CBF projection expose measured safety trade-offs;
neither provides a formal guarantee or met every safety target.

The explicit factorized target/role allocator, option-level PPO buffers, and
assignment-conditioned controller are implemented and tested. The learned
allocator collapsed to the no-target action during development, so it is not
retained. Switching-aware Hungarian assignment provides a strong explicit
assignment diagnostic but reduces mission interception with the current
low-level controller.

Packed sparse relation execution is numerically equivalent to padded execution.
It reduces exact tensor storage for top-k graphs but is slower in the current
CPU implementation, so padded execution remains the default. The retained
distance actor can be evaluated with fixed-capacity masks, injected defender
failures, and reserve activation using:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.evaluate_variable_resources \
  --checkpoint runs/stage4_da_penalty_low_final_seed0/checkpoints/best_mission.pt \
  --base-env-config configs/stage2/stage4_penalty_low.yaml \
  --seed-file configs/evaluation/stage4_ood_test_seeds.json \
  --architecture-freeze reports/stage4_architecture_freeze.json \
  --output outputs/stage4/variable_resources_ood_seed0
```

The complete evidence and limitations are in
`reports/stage4_implementation_and_results.md`. Stage 4 is not tagged as a
validated release because the learned hierarchy failed its retention gate and
the full five-training-seed OOD matrix is incomplete.

## Stage 4B target curriculum

Stage 4B adds an actor-safe assignment context, target-conditioned motion,
observable Hungarian teacher, reproducible demonstration dataset,
capacity-compatible target pointer, balanced behavior cloning, target-only
option PPO, teacher provenance, no-target curriculum, minimum dwell, and
retention-controlled joint fine-tuning. Roles and learned deployment remain
out of scope.

The curriculum fixes the original trivial no-target collapse: three BC seeds
reach 0.863–0.867 held-out teacher agreement, and three PPO seeds retain
nontrivial target distributions with no invalid selections. It does not,
however, recover mission performance consistently. The teacher, H2, H3, and
H4 gates all fail against their paired H0 baselines. Consequently the Stage 4B
sealed/OOD partitions remain unopened, the guarded continuation launcher
refuses to run, and no validated tag is created. See
`reports/stage4b_implementation_and_results.md`.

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

Generate one reproducible simulation GIF for each built-in attacker mode with:

```bash
conda run -n zacks python -m pip install -e '.[video]'

conda run --no-capture-output -n zacks python -m \
  uav_swarm_defense.cli.visualize_attacker_modes \
  --config configs/stage2/fixed_team_multi_wave.yaml \
  --output-dir outputs/attacker_mode_samples \
  --policy assignment --seed 42 --fps 10 --frame-stride 3
```

This runs one episode each for `direct`, `reactive`, `apollonius_approx`, and
`coordinated_split`. The command uses the same seed, spawn geometry, and
defender policy for every mode. It writes four GIFs, the exact resolved config
for each sample, `manifest.json` with episode metrics, and an embeddable
`README.md` visual index. Add `--overwrite` to replace only those known output
files, or use `--modes direct reactive` to render a subset.

Mission, resource, coordination, communication, safety, and computational
metrics are available through `env.get_metrics()` and are JSON serializable.

## Extension points

Add a scripted attacker by implementing the `AttackerStrategy` protocol and
registering it in `attackers/registry.py`; the complete procedure is in
[adding_attacker_strategy.md](docs/adding_attacker_strategy.md). New actor
encoders can implement the policy-encoder interface; centralized critics can
consume `env.state()` without changing the decentralized actor boundary.
Alternative safety controllers can use the safety-filter interface without
changing physics.

Known limitations: planar kinematics, approximate reachability, scripted
communication, point/threshold event geometry, and Matplotlib rendering.
Stage 1 intentionally excludes training, learned communication, exact
differential-game solutions, acados, ROS, PX4, Gazebo, 6-DoF physics, and
hardware interfaces.
