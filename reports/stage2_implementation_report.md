# Stage 2 Implementation Report

> Historical note: the original Stage 2 smoke evidence below is retained for
> provenance. Stage 2.6 corrections and six seeded curriculum experiments
> supersede its scientific-readiness conclusions; see
> `reports/stage2_6_hardening_report.md`.

## Outcome

Package version `0.2.1` implements reproducible parameter-shared IPPO and
MAPPO baselines for continuous defender motion. Stage 1.5 was frozen at Git
tag `stage1-v0.1.1` before the learning stack was added.

## Runtime

- Python 3.14.4
- PyTorch 2.12.0+cu130
- CUDA build 13.0
- NVIDIA GeForce RTX 5090
- NumPy 2.4.6
- Gymnasium 1.3.0
- PettingZoo 1.26.1
- Pydantic 2.13.4
- TensorBoard 2.21.0

PyTorch remained externally managed and was not reinstalled. The complete
Conda and pip snapshots are in `reports/zacks_environment_snapshot.txt`.

## Files and architecture

New packages under `learning`, `networks`, `buffers`, `algorithms`, and
`vector_env` contain configuration, seeding, observation adaptation, the
squashed distribution, networks, GAE/PPO, rollout storage, training, and
synchronous vectorization. Learned evaluation and four CLIs cover training,
checkpoint evaluation, paired comparison, and checkpoint inspection. Four
Stage 2 environments, five learning configurations, four 20-seed evaluation
sets, and 14 Stage 2 test modules were added.

Stage 1 files modified during hardening were configuration models, default
configuration, reachability, events, metrics, the parallel environment,
documentation, dependency metadata, and regression tests.

## Stage 1.5 fixes

- Interception time now solves the capture-radius quadratic and robustly
  handles immediate, linear, tangent, impossible, masked, and clipped cases.
- Activation delay `k` now means exactly `k` complete subsequent transitions;
  requests cannot shorten a pending timer, energy is rechecked, and cost and
  metrics are charged once.
- Deployment command 2 is documented and reported as
  `deactivate_in_place`; hybrid configurations emit a warning.
- Captures have deterministic defender attribution, supporter lists,
  collision pairs, per-defender metrics, and coalition counts. A coalition is
  a capture with at least two active, alive defenders within
  `capture_support_radius`.
- Target conflicts include only active/alive defenders assigned to currently
  active valid attacker slots.
- Scenario exports separate immutable reset state from evolving current state
  and record derived RNG-stream seeds.
- Strict mode validates numerical state, masks, assignments, exclusivity,
  time consistency, and active-entity arena bounds.

## Observations and networks

The actor feature order and every exact dimension are documented in
`reports/stage2_observation_layout.md`. For the smoke environment:

- actor/local IPPO critic input: 106;
- centralized state: 68;
- ego: 14;
- MAPPO critic input: 82;
- action: 2.

Smoke networks use two 64-unit `Tanh` hidden layers. Fixed-team configurations
use two 256-unit layers. Linear layers use orthogonal initialization and zero
biases; actor output gain is 0.01 and critic output gain is 1.0. All defenders
share one actor and one critic. No actor receives centralized state.

## Policy, buffer, and PPO

The actor uses a diagonal Gaussian with a learnable global clamped log
standard deviation followed by `tanh`. Corrected log probabilities include
the tanh Jacobian. Evaluation uses a clamped inverse tanh. Logged entropy is
the consistent Monte Carlo estimate `-log π(a|s)`.

Rollouts are preallocated on CPU with shapes `[T,E,N,...]` for observations,
ego, actions, log probabilities, values, rewards, termination, truncation,
active masks, advantages, and returns; centralized states use `[T,E,S]`.
Only active samples enter deterministic seeded minibatches.

GAE zero-bootstraps true terminations, bootstraps time-limit truncations from
preserved final observations, and stops the recursive trace at either episode
boundary. Active masks zero inactive entries and control normalization and
all actor, critic, and entropy reductions.

PPO uses clipped policy and value objectives, separate Adam optimizers,
separate gradient clipping, optional target-KL stopping, learning-rate
annealing, and explicit non-finite loss failures.

## Vectorization, checkpoints, and logging

The synchronous wrapper creates independent seeded environments, batches
fixed-agent arrays, preserves final observations/states and episode metrics,
and auto-resets only after complete termination or truncation.

Checkpoints include schema/package versions, algorithm and global step,
network and optimizer states, resolved configs, observation/action layouts,
RNG states, normalization state, and best metric. Architecture dimensions are
validated on evaluation and resume. Resume restores networks, optimizers, and
process RNG state.

Each run contains a manifest, resolved YAML, layout JSON, CSV metrics,
TensorBoard events, latest/best/periodic checkpoints, and a Markdown summary.

## Verification

- Tests: 93 passed, 0 failed after Stage 2.6 hardening.
- Coverage: 76% overall.
- Ruff lint: passed.
- Ruff format check: passed.
- MyPy: passed across 112 source files.
- PettingZoo/environment validation: passed.
- Package import reports `0.2.1`.

## Smoke training

Both runs used seed 42, four synchronous environments, 128 rollout steps,
20,480 total environment steps, three PPO epochs, four minibatches, and
64-by-64 networks.

| Algorithm | Best 5-seed development interception rate | Final 5-seed rate | Numerical failures |
|---|---:|---:|---:|
| IPPO | 1.000 | 1.000 | 0 |
| MAPPO | 0.700 | 0.700 | 0 |

These smoke runs verify execution and checkpoint behavior, not convergence or
statistical superiority.

## Deterministic evaluation and paired comparison

MAPPO best checkpoint over the fixed 20 easy seeds:

- mean interception rate: 0.925;
- standard deviation: 0.179;
- perfect-defense rate: 0.850;
- mean penetrations: 0.150;
- mean deterministic return: 3.350.

| Policy | Mean interception rate | Mean penetrations | Perfect-defense rate |
|---|---:|---:|---:|
| assignment policy | 1.000 | 0.000 | 1.000 |
| IPPO smoke best | 1.000 | 0.000 | 1.000 |
| MAPPO smoke best | 0.925 | 0.150 | 0.850 |
| nearest attacker | 1.000 | 0.000 | 1.000 |
| random | 0.225 | 1.550 | 0.050 |
| reachability greedy | 0.975 | 0.050 | 0.950 |

No statistical-significance or centralized-critic advantage claim is made
from these smoke results. Here, IPPO performed better than MAPPO on the easy
scenario.

## Performance

The 10,000-step saturation benchmark measured 608.49 steps/s versus the
previously reported approximately 631 steps/s. The synchronous wrapper
measured approximately 1,370 aggregate easy-scenario environment steps/s for
1, 4, 8, and 16 environments. Detailed results and limitations are in
`reports/stage2_performance_benchmark.md`.

## Known limitations and deviations

- Periodic smoke evaluation uses five episodes to keep this implementation
  task short; the required final comparison uses all 20 fixed seeds.
- The vector wrapper is synchronous and single-process.
- Observation and return normalization interfaces exist but are disabled and
  are not wired into the baseline trainer.
- Video evaluation is not exposed by the new checkpoint CLI.
- Resume starts fresh environment episodes at the checkpoint boundary; it
  restores process RNG state but does not serialize an in-progress vector
  environment.
- GPU utilization percentage was not sampled; GPU memory and measured
  throughput are reported.
- Smoke learning is intentionally short and does not establish MAPPO
  superiority.

## Recommended Stage 3

First repeat IPPO/MAPPO across multiple seeds on the fixed-team scenario and
add subprocess vectorization if collection is limiting. Then implement the
planned fully connected, distance, top-k, GAT, and reachability-feature graph
MAPPO ablations while preserving the same seeds, evaluator, masks, checkpoint
schema, and local-actor execution boundary.
