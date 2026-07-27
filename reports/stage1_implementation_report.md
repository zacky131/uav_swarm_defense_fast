# Stage 1 Implementation Report

Report date: 2026-07-27

## Summary

Stage 1 delivers an installable, src-layout Python package for deterministic,
headless multi-agent UAV swarm-defense research. It includes typed scenario
configuration; fixed-capacity NumPy state; constrained planar dynamics;
multi-wave spawning; direct, reactive, approximate time-to-arrival, and
coordinated attacker behavior; PettingZoo Parallel and Gymnasium interfaces;
partial sensing; communication topology, delay, and loss accounting;
reachability estimates; a heterogeneous NumPy graph; heuristic policies;
rendering; evaluation CLIs; tests; and documentation.

The existing `zacks` environment and PyTorch installation were preserved.

## Repository tree

```text
uav_swarm_defense_fast/
├── configs/                 # default plus six research scenarios
├── docs/                    # architecture and scientific/API specifications
├── outputs/
│   ├── nearest_test/
│   └── reachability_test/
├── reports/
│   ├── environment_audit.md
│   └── stage1_implementation_report.md
├── scripts/                 # setup, validation, rollout, benchmark, snapshot
├── src/uav_swarm_defense/
│   ├── actions/
│   ├── attackers/
│   ├── cli/
│   ├── config/
│   ├── controllers/
│   ├── core/
│   ├── envs/
│   ├── evaluation/
│   ├── graph/
│   ├── observations/
│   ├── policies/
│   └── scenarios/
├── tests/
├── LICENSE
├── README.md
└── pyproject.toml
```

## Runtime and dependencies

- Python 3.14.4
- Linux 7.0.0-28-generic x86_64, glibc 2.39
- NumPy 2.4.6
- PyTorch 2.12.0+cu130 (unchanged)
- CUDA build 13.0; CUDA available
- GPU: NVIDIA GeForce RTX 5090
- Gymnasium 1.3.0
- PettingZoo 1.26.1
- Pydantic 2.13.4
- pytest 9.1.1
- Ruff 0.16.0
- MyPy 2.3.0

The ROS 2 `launch_testing` and `launch_ros` pytest entry points installed in
the environment are incompatible with pytest 9. Project configuration disables
only those two plugins; other installed plugins remain available.

## Configuration and scenarios

Typed strict models cover arena, simulation, defenders, attackers, spawning,
sensing, communication, rewards, observations, actions, graph, rendering, and
scenario identity. YAML overrides recursively merge with `default.yaml`,
reject unknown fields, validate cross-field physical constraints, include
schema version `1.0`, and serialize resolved configurations.

Created configurations:

- `default.yaml`
- `easy_debug.yaml`
- `multi_wave.yaml`
- `saturation.yaml`
- `coordinated_split.yaml`
- `noisy_partial_observation.yaml`
- `zero_shot_large.yaml`

All seven configurations load successfully.

## Interface dimensions

Default configuration:

- Possible agents: 8 fixed defender identities
- Motion action: `Box(-1, 1, (2,), float32)`
- Hybrid action: motion `(2,)`, deployment `Discrete(3)`, target
  `Discrete(max_attackers + 1)`
- Ego observation: 14
- Defender entity features: 12; tensor `[8, 12]`
- Attacker entity features: 14; tensor `[40, 14]`
- Base summary: 6
- Centralized state: `(488,)`

Graph feature dimensions:

- Defender node: 10
- Attacker node: 10
- Asset node: 4
- Defender-defender edge: 10
- Defender-attacker edge: 13
- Attacker-asset edge: 5

Graph pruning supports complete, range, top-k distance, top-k reachability,
and top-k tactical relevance with deterministic tie handling.

## Strategies, controllers, and policies

Attacker strategies:

- direct
- reactive defender avoidance
- `apollonius_approx` candidate-point time-to-arrival heuristic
- coordinated split sectors

The approximation is documented as a heuristic, not an exact globally optimal
Apollonius solution.

Baseline policies:

- seeded random
- nearest detected attacker
- earliest projected penetration
- reachability greedy
- Hungarian assignment

All target policies use the replaceable kinematic guidance-controller protocol.

## Verification

- Editable import: pass; package version `0.1.0`
- PettingZoo Parallel API validation: pass
- Observation containment: pass
- Deterministic reset: pass
- Finite random rollout: pass
- All scenario loading: pass
- RGB renderer: pass, frame shape `(600, 800, 3)`
- Shell syntax checks: pass
- Placeholder audit (`TODO`, `pass`, `NotImplementedError`): clean
- Tests: **44 passed**
- Coverage: **74% overall**; core dynamics, geometry, events, reachability,
  metrics, rewards, state, termination, and guidance are at 100%
- Ruff check: pass, zero errors
- Ruff format check: pass
- MyPy: pass, no issues in 76 source files

## Benchmark

Measured with `configs/saturation.yaml`, seed 42, 10,000 headless steps:

- Wall clock: 15.8373 s
- Throughput: 631.42 environment steps/s
- Average latency: 1.5409 ms
- p95 latency: 2.4860 ms
- Resident memory: 58.77 MiB
- Dimensions: 8 defenders, 40 attacker slots

This is a measured local result, not a performance guarantee.

## Rollout results and generated files

Nearest-attacker, two episodes, seeds 42–43:

- Mean interception rate: 0.175
- Mean interceptions: 3.5 / 20
- Mean penetrations: 15.5
- Mean episode duration: 97.0 s

Reachability-greedy, five episodes, seeds 42–46:

- Mean interception rate: 0.23
- Mean interceptions: 4.6 / 20
- Mean penetrations: 15.4
- Mean episode duration: 75.2 s

Each output directory contains:

- `resolved_config.json`
- `episode_metrics.csv`
- `aggregate_metrics.json`

## Reproducibility

Reset seeds are expanded into independent NumPy generator streams for scenario
geometry, spawning, sensing noise, packet loss, and attacker behavior. The
spawn schedule is fully precomputed and exportable. Evaluation records episode
seeds and saves resolved configurations. No simulator logic uses Python's
global `random` module or NumPy's global random functions.

## Known limitations and deviations

- The physics model is planar kinematics, not 6-DoF aerodynamics.
- Interception and graph reachability use documented constant-velocity and
  turn-delay approximations.
- Communication queues model delivery time and packet loss and expose channel
  costs; Stage 1 does not simulate byte-level protocols.
- False-positive count is schema-ready but synthetic false tracks are not yet
  emitted; it remains disabled in all supplied scenarios.
- `team_share` is schema-ready, while the current environment returns the
  fully shared default team reward.
- Optional line-of-sight is available as a sensing hook rather than a YAML
  obstacle model.
- RGB and human rendering are implemented; trajectory overlays and automatic
  CLI video capture remain minimal. An optional ImageIO video writer is
  provided.
- The output quality of simple heuristics is a baseline, not a tuned scientific
  result.

MAPPO optimization, learned communication, neural graph encoders, exact
differential games, acados MPC, ROS 2, PX4, Gazebo, and hardware integration
remain intentionally outside Stage 1.

## Recommended next stage

Stage 2 should freeze scenario splits and metric definitions, add vectorized
environment batching, introduce graph-encoded hierarchical MAPPO with masked
hybrid actions, and validate learning against the five heuristic baselines.
The guidance-controller protocol should then be implemented by an MPC adapter
without changing environment dynamics.
