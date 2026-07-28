# Stage 2.7 MAPPO Critic Screening

## Controlled design

All variants used the same parameter-shared actor, environment, rollout
length, PPO coefficients, optimizer settings, validation/test partitions, and
150,000-transition budget. Only the centralized critic changed.

- M1: centralized state plus local ego, agent-conditioned value.
- M2: centralized state only, one team value broadcast to defenders.
- M3: M1 with training-only running input normalization.
- M4: masked defender/attacker mean pooling plus ego and asset encoders. This is
  an entity-pooled MLP critic, not a graph network.

Seed 0 screened all variants. M2 and M4 were retained using validation mission
score before inspecting held-out test results, then trained on seeds 1 and 2.

## Seed-0 screening

| Variant | Best step | Validation interception | Validation mission | Penetrations | Collisions | Test interception | Critic parameters |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 agent-conditioned | 120,832 | 0.556 | 0.389 | 2.67 | 1.67 | 0.507 | 50,305 |
| M2 team-value | 150,000 | 0.683 | 0.518 | 1.90 | 3.50 | 0.697 | 48,513 |
| M3 normalized | 120,832 | 0.667 | 0.509 | 2.00 | 2.87 | 0.597 | 50,305 |
| M4 entity-pooled | 90,112 | 0.667 | 0.548 | 2.00 | 0.93 | 0.660 | 104,705 |

Held-out test results were diagnostic only and were not used to retain M2/M4.

## Retained three-seed results

| Variant | Seed | Best validation interception | Best validation mission | Test interception | Test penetrations | Test collisions |
|---|---:|---:|---:|---:|---:|---:|
| M2 | 0 | 0.683 | 0.518 | 0.697 | 1.82 | 3.26 |
| M2 | 1 | 0.556 | 0.347 | 0.510 | 2.94 | 3.70 |
| M2 | 2 | 0.628 | 0.498 | 0.557 | 2.66 | 2.68 |
| M4 | 0 | 0.667 | 0.548 | 0.660 | 2.04 | 1.64 |
| M4 | 1 | 0.439 | 0.271 | 0.440 | 3.36 | 0.00 |
| M4 | 2 | 0.461 | 0.235 | 0.397 | 3.62 | 4.20 |

Three-seed means:

- M2 validation mission score: **0.454**
- M4 validation mission score: **0.351**
- M2 held-out interception: **0.588**
- M4 held-out interception: **0.499**

## Training health and performance

| Variant/run group | Explained variance | Value loss | Critic grad norm | Policy KL | Rollout steps/s | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|
| M1 seed 0 | 0.618 | 0.718 | 1.014 | 0.00193 | 717 | 250 |
| M2 mean, seeds 0–2 | 0.632 | 0.660 | 0.921 | 0.00193 | 711 | 253 |
| M3 seed 0 | 0.723 | 0.673 | 0.519 | 0.00200 | 704 | 253 |
| M4 mean, seeds 0–2 | 0.649 | 0.621 | 0.782 | 0.00185 | 684 | 265 |

Advantage variance remained approximately 1.0 by construction, all numeric
metrics were finite, and no run showed action-distribution saturation or
numerical failure. M3 achieved the strongest critic explained variance but did
not translate that into the best safety-aware mission score. M4 was promising
on seed 0 but substantially less stable across seeds and doubled the critic
parameter count.

## Selection

**M2 team-value is selected for fixed-team MAPPO.** It matches the shared team
reward semantics, has the best three-seed validation mission score, the best
three-seed held-out interception, fewer parameters than M1, and comparable
throughput. This is a centralized MLP critic and introduces no graph novelty.
