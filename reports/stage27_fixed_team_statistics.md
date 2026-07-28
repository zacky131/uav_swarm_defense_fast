# Stage 2.7 Fixed-Team Statistics

## Protocol

Every checkpoint was selected only on 30 validation seeds (`3000`–`3029`) with
the collision-aware mission score. Final deterministic evaluation used 60
previously sealed seeds (`3300`–`3359`). Episodes are first aggregated within
each training seed; the table then reports variability across five independent
training seeds. Confidence intervals are 10,000-resample percentile bootstrap
intervals over those five seed means, not pooled episode intervals.

## Primary five-seed results

| Method | Interception mean ± SD | Seed-level 95% CI | Penetrations | Collisions | Return |
|---|---:|---:|---:|---:|---:|
| IPPO scratch | 0.130 ± 0.031 | [0.106, 0.154] | 10.44 | 0.49 | -9.40 |
| IPPO Phase-B full transfer | **0.293 ± 0.074** | **[0.235, 0.351]** | **8.48** | 3.34 | **-6.60** |
| MAPPO M2 scratch | 0.119 ± 0.016 | [0.108, 0.132] | 10.57 | 0.57 | -9.69 |
| MAPPO M2 full transfer | 0.201 ± 0.086 | [0.136, 0.267] | 9.58 | 3.39 | -8.63 |
| MAPPO M2 actor-only | 0.197 ± 0.090 | [0.128, 0.269] | 9.63 | **2.34** | -8.29 |

IPPO Phase-B transfer improved interception over IPPO scratch by 0.163
(paired seed-level 95% CI [0.095, 0.225], paired effect size dz 1.96).
MAPPO full transfer improved over MAPPO scratch by 0.083 [0.008, 0.151];
actor-only improved by 0.078 [0.021, 0.136]. Full minus actor-only was only
0.004 [-0.104, 0.093], so these data do not justify preferring full critic
transfer. Actor-only had one fewer collision per episode on average.

## Scenario-paired comparison with random

Random achieved 0.042 mean interception. Averaging the five learned policies
within each scenario, every method exceeded random:

| Method | Mean paired improvement | Scenario-level 95% CI |
|---|---:|---:|
| IPPO scratch | +0.088 | [0.071, 0.105] |
| IPPO Phase-B full transfer | **+0.251** | **[0.232, 0.271]** |
| MAPPO M2 scratch | +0.077 | [0.058, 0.097] |
| MAPPO M2 full transfer | +0.160 | [0.142, 0.177] |
| MAPPO M2 actor-only | +0.155 | [0.136, 0.174] |

The assignment heuristic achieved 0.500 with 5.05 collisions. The best learned
training seed, IPPO Phase-B seed 0, reached 0.382 with 3.55 collisions; the
five-seed learned mean did not match assignment. Nearest and reachability
heuristics had lower interception than assignment and extremely high collision
counts (1,029.63 and 784.00), demonstrating why interception alone is not an
adequate selection criterion.

## Safety and efficiency

| Method | Minimum separation | Boundary violations | Distance traveled | Mean interception time |
|---|---:|---:|---:|---:|
| IPPO scratch | 8.91 | 2.64 | 193.9 | 25.38 |
| IPPO Phase-B full transfer | 1.50 | 19.18 | 938.0 | 25.85 |
| MAPPO M2 scratch | 10.27 | 2.92 | 115.5 | 24.14 |
| MAPPO M2 full transfer | 3.99 | 15.61 | 796.0 | 24.19 |
| MAPPO M2 actor-only | 6.42 | 8.92 | 643.6 | 23.51 |

Curriculum transfer raises interception by producing much more active pursuit,
but also raises distance, boundary exposure, and collisions. Actor-only MAPPO
offers nearly identical interception to full transfer with better mean safety
and efficiency metrics, although both have high between-seed variability.

## Validation-to-test behavior

All selected checkpoints had lower interception on the sealed partition than
on validation. Mean gaps were approximately 0.026 (IPPO scratch), 0.028 (IPPO
Phase-B), 0.026 (MAPPO scratch), 0.035 (MAPPO full), and 0.023 (MAPPO
actor-only). No sealed-test result influenced critic, curriculum, transfer, or
checkpoint selection.

The complete seed summaries, medians, IQRs, bootstrap intervals, paired effects,
and validation gaps are retained in
`outputs/stage27/fixed_team_primary_statistics.json`.
