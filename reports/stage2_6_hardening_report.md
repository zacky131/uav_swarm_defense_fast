# Stage 2.6 Hardening and Curriculum Report

## Decision

Stage 2.6 corrects the scientific and traceability defects identified by the
Stage 2.5 audit. The corrected implementation is suitable for freezing as the
`stage2-v0.2.1` engineering and intermediate-curriculum baseline.

Graph-MAPPO experiments remain gated on a transfer-compatible fixed-team
curriculum and longer fixed-team evidence. The existing 50k fixed-team runs
are diagnostic only.

## Correctness and reproducibility changes

- Periodic evaluation and checkpoints use persistent threshold-crossing
  schedules instead of exact modulo equality.
- The final rollout is shortened where possible and requested versus completed
  environment steps are recorded explicitly.
- New schema-2.1 checkpoints store the next evaluation/checkpoint thresholds
  and PPO update index. Schema-2.0 checkpoints remain loadable.
- Squashed-policy entropy is estimated from fresh current-policy samples.
- PPO evaluates stored pre-tanh actions directly with a stable Jacobian,
  avoiding inverse-tanh precision loss.
- Validation and final-test seed files are explicit, unique, and disjoint.
- Checkpoint evaluation compares the complete observation layout, action
  structure, motion-only environment contract, package minor version, and
  checkpoint schema.
- Paired checkpoint output identifiers include both run and checkpoint names,
  and duplicate identifiers are rejected.
- Training refuses a populated run directory unless resuming or explicitly
  overwriting it. Resumed CSV schemas are validated.
- Public environment accessors replace learning/evaluation access to private
  active-mask and trajectory fields.
- Checkpoint inspection now reports actor, critic, state, ego and action
  dimensions, capacities, scenario, seed source, and best metric.

## Regression evidence

Targeted tests cover:

- non-divisible evaluation and checkpoint intervals;
- final-rollout step accounting;
- current-policy entropy sampling;
- exact stored pre-tanh log probability;
- unique paired output identifiers;
- full layout compatibility with equal flat dimensions;
- seed partition overlap and duplicate rejection;
- run-directory collision rejection;
- transfer compatibility between fixed-layout curriculum and fixed-team
  observation/state shapes.

For an 8-environment, 128-step rollout, the intermediate experiments crossed
their schedules at:

```text
evaluation: 16384, 32768, 48128, 64512, 80000
checkpoint: 25600, 50176, 75776
```

Every one of the six runs produced these five evaluation rows, three periodic
checkpoints, `latest.pt`, and `best.pt`.

## Intermediate curriculum

`intermediate_curriculum.yaml` uses:

- three active defenders;
- six direct attackers in two waves;
- full sensing and no noise or packet loss;
- moderate capture radius and speed advantage;
- no deployment decisions.

Its held-out 20-seed heuristic difficulty is:

| Policy | Interception rate | Mean penetrations | Perfect defense |
|---|---:|---:|---:|
| Random | 0.233 | 4.60 | 0.00 |
| Nearest attacker | 0.658 | 2.05 | 0.00 |
| Earliest penetration | 0.742 | 1.55 | 0.05 |
| Reachability greedy | 0.683 | 1.90 | 0.00 |
| Assignment | 0.617 | 2.30 | 0.00 |

The scenario therefore has meaningful headroom without the easy scenario's
ceiling.

## Six seeded curriculum runs

All runs used 80,000 requested and completed environment steps, eight
synchronous environments, 128-step rollouts, four PPO epochs, eight
minibatches, 128-by-128 networks, ten validation seeds, and twenty untouched
final-test seeds.

| Algorithm | Seed | Best validation rate | Test rate | Test penetrations | Test collisions | Paired gain over random |
|---|---:|---:|---:|---:|---:|---:|
| IPPO | 0 | 0.933 | 0.800 | 1.20 | 1.70 | +0.567 |
| IPPO | 1 | 0.767 | 0.675 | 1.95 | 0.55 | +0.442 |
| IPPO | 2 | 0.950 | 0.775 | 1.35 | 0.60 | +0.542 |
| MAPPO | 0 | 0.533 | 0.483 | 3.10 | 0.00 | +0.250 |
| MAPPO | 1 | 0.633 | 0.542 | 2.75 | 0.55 | +0.308 |
| MAPPO | 2 | 0.517 | 0.500 | 3.00 | 0.10 | +0.267 |

Across seeds:

- IPPO mean test interception rate: 0.750;
- MAPPO mean test interception rate: 0.508;
- random test interception rate: 0.233.

All numeric training metrics were finite. Mean training interception rate
increased from the first ten to the last ten updates for every seed:

| Algorithm | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| IPPO | 0.236 → 0.711 | 0.248 → 0.608 | 0.321 → 0.758 |
| MAPPO | 0.243 → 0.364 | 0.260 → 0.425 | 0.296 → 0.408 |

Action saturation remained below 0.05 in every run. The results establish
repeatable learning above random, but do not show a centralized-critic
advantage: IPPO is stronger in this curriculum.

Resolved configurations, manifests, training/evaluation CSV files, and paired
test results are archived under `reports/stage26_experiments/`. Checkpoints and
TensorBoard event files remain under ignored `runs/` directories.

## Fixed-team diagnosis

The old 50k fixed-team runs performed only 25 PPO updates and were trained
before the entropy and scheduling corrections:

| Algorithm | Mean validation interception | Seed range | Random reference | Assignment reference |
|---|---:|---:|---:|---:|
| IPPO | 0.083 | 0.063–0.113 | 0.054 | 0.517 |
| MAPPO | 0.106 | 0.083–0.121 | 0.054 | 0.517 |

Their critics did not numerically collapse, action saturation stayed below
0.04, and entropy remained around 1.06–1.23. The dominant diagnosis is
insufficient actor learning under a much harsher, sparse-credit scenario:

- only 25 updates;
- 12 attackers including reactive waves;
- limited sensing;
- smaller capture radius;
- weaker initial defender speed;
- no implemented dense progress reward;
- learning rate nearly annealed to zero by the final update.

Blindly extending these invalidated v0.2.0 runs is not recommended. The new
`fixed_layout_curriculum.yaml` preserves the exact 4-defender/20-slot actor,
critic and state dimensions of `fixed_team_multi_wave.yaml` while scheduling
only six direct attackers. The next experiment should train three seeds on
that bridge, then resume same-seed checkpoints into 300k-or-longer fixed-team
budgets with held-out test evaluation.

The three-defender curriculum demonstrates learning correctness but cannot
transfer weights directly because its structural observation dimension is
different.

## Remaining limitations

- MAPPO needs tuning or additional samples before it is competitive with IPPO.
- Resume restores process RNG and schedule state but not an in-progress vector
  environment.
- The current synchronous wrapper is single-process.
- Long fixed-team corrected runs have intentionally not been launched until
  the transfer-compatible bridge is validated.
- No graph encoder or Stage 3 novelty is included.
