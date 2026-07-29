# Stage 3 Primary Statistics

## Frozen analysis

The primary in-distribution comparison uses the 100-scenario sealed partition
exactly once after architecture and checkpoint selection were frozen. The
partition was not used by the trainer or by any development, screening, or
validation decision.

For learned methods, episode outcomes are first aggregated within training
seed. Across-seed estimates and bootstrap intervals then treat training seed
as the experimental replicate, avoiding pseudoreplication from treating 100
evaluation scenarios as 100 independently trained policies. Scenario-paired
effects against random and Hungarian assignment average the learned policies
over their training seeds before pairing by scenario.

The primary methods have five training seeds. The frozen M1 diagnostic and the
two graph-critic ablations have three available training seeds and are labeled
exploratory. In particular, a strong three-seed graph-critic result is not
promoted to the five-seed primary reachability claim.

## Results

### Mission results

Intervals are across training seeds. Parenthetical `(3)` marks exploratory
three-seed controls; all other learned rows use five seeds.

| Method | Interception, mean [95% CI] | Penetrations | Perfect defense | Return |
|---|---:|---:|---:|---:|
| F0 frozen IPPO | 0.309 [0.258, 0.361] | 8.29 | 0.000 | -6.29 |
| C0 M1 MAPPO (3) | 0.119 [0.116, 0.122] | 10.57 | 0.000 | -13.17 |
| C1 M2 MAPPO | 0.214 [0.154, 0.274] | 9.43 | 0.000 | -8.29 |
| C1 M2 actor only | 0.196 [0.132, 0.261] | 9.64 | 0.000 | -8.27 |
| S1 DeepSets | 0.459 [0.288, 0.571] | 6.49 | 0.004 | -2.48 |
| **G2 distance relation** | **0.844 [0.776, 0.899]** | **1.87** | **0.200** | **6.26** |
| G4 reachability relation | 0.478 [0.211, 0.745] | 6.27 | 0.056 | -1.69 |
| G5 reachability top-k | 0.546 [0.251, 0.841] | 5.45 | 0.090 | -0.37 |
| GC flat actor + graph critic (3) | 0.211 [0.115, 0.397] | 9.46 | 0.000 | -7.62 |
| GAC reachability actor + graph critic (3) | 0.887 [0.864, 0.905] | 1.36 | 0.297 | 7.18 |

The five G2 training-seed means are 0.833, 0.857, 0.927, 0.722, and
0.883. G2 improves over DeepSets by 0.385 [0.215, 0.610] and return by
8.74 [4.84, 13.33] in paired training-seed analysis. Its scenario-paired
interception advantage is 0.322 [0.299, 0.344] over Hungarian assignment.
G4 is 0.366 [0.107, 0.625] below G2, so observed reachability edge semantics
do not improve the retained generic graph.

G5 has three strong seeds and two collapsed seeds (0.107, 0.793, 0.839,
0.868, 0.123). Its mean advantage over full G4 is only 0.068
[-0.437, 0.574]. DeepSets likewise has one collapsed seed; its paired
interception improvement over F0 is 0.150 [-0.026, 0.289].

### Safety results

| Method | Unique collision events | Pair-steps | Contact seconds | Episodes with collision | Minimum separation | Boundary entries | Boundary seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 IPPO | 1.21 | 3.97 | 0.79 | 0.67 | 1.52 | 1.93 | 3.85 |
| C1 M2 MAPPO | 1.09 | 3.13 | 0.63 | 0.48 | 4.01 | 1.29 | 3.08 |
| S1 DeepSets | 0.94 | 3.16 | 0.63 | 0.55 | 2.18 | 1.88 | 3.39 |
| G2 distance relation | 2.02 | 6.84 | 1.37 | 0.83 | 0.92 | 2.31 | 4.06 |
| G4 reachability relation | 0.71 | 1.78 | 0.36 | 0.41 | 5.25 | 1.57 | 2.64 |
| G5 reachability top-k | 1.09 | 5.30 | 1.06 | 0.47 | 5.69 | 1.48 | 2.51 |
| GAC reachability + graph critic (3) | 1.83 | 6.78 | 1.36 | 0.82 | 0.95 | 2.52 | 4.53 |

G2's interception gain is not a safety-at-matched-interception result. Relative
to DeepSets it adds 1.08 [0.69, 1.57] unique collision starts and 0.74
[0.34, 1.13] contact seconds per episode. G4 is safer but substantially less
effective. Every Stage 3 checkpoint was feasible on validation under the
declared contact-fraction constraints; those constraints are selection rules,
not guarantees on sealed or OOD episodes.

The implemented target-conflict, switch, and redundant-pursuit counters are
zero for these learned policies because they do not expose an explicit
discrete target assignment. Coalition captures remain informative: 0.16 for
F0, 0.32 for DeepSets, 1.11 for G2, 0.36 for G4, and 0.61 for G5 per episode.

### Frozen heuristics

| Heuristic | Interception | Collision events | Collision seconds | Boundary entries | Boundary seconds | Return |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.053 | 0.75 | 1.57 | 8.07 | 78.81 | -31.56 |
| Hungarian assignment | 0.523 | 0.66 | 1.81 | 4.34 | 29.09 | -7.97 |
| Earliest penetration | 0.443 | 4.37 | 14.58 | 3.37 | 17.36 | -13.33 |
| Reachability greedy | 0.395 | 7.97 | 141.95 | 2.76 | 8.95 | -76.07 |

### Actor/critic interpretation

The three-seed GAC result is strong and consistent, whereas the graph critic
with a flat actor remains weak. GAC improves over the matching G4/M2 seeds by
0.309 [0.098, 0.731] and over flat-actor GC by 0.676 [0.495, 0.783].
Because GAC has only three training seeds, it is an exploratory actor/critic
interaction result and is not promoted over the five-seed G2 primary result.

## Reporting boundary

- M2 is labeled “Team-value MAPPO with parameter-shared decentralized actor.”
- Frozen Stage 2.7 checkpoints are reevaluated under the corrected public
  observation boundary; their training distribution predates that correction.
- Collision events, collision pair-steps, and collision contact time remain
  separate quantities.
- No result is described as uncertainty-aware reachability, learned
  communication, formal safety, or real-world deployment.
