# Stage 4.1 Distance Graph Actor-Critic

The architecture was frozen on validation before the 100-scenario confirmation partition was opened. Training seed is the replicate.

| Method | Seed | Interception | Penetrations | Perfect defense | Collision events | Collision contact (s) | Boundary contact (s) | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D-A | 0 | 0.822 | 2.14 | 0.050 | 1.88 | 0.98 | 3.33 | 6.10 |
| D-A | 1 | 0.861 | 1.67 | 0.150 | 1.48 | 0.95 | 3.76 | 6.95 |
| D-A | 2 | 0.932 | 0.81 | 0.450 | 1.90 | 1.16 | 4.85 | 8.30 |
| D-A | 3 | 0.749 | 3.01 | 0.030 | 1.78 | 1.21 | 2.67 | 4.40 |
| D-A | 4 | 0.880 | 1.44 | 0.240 | 1.78 | 1.06 | 4.33 | 7.21 |
| D-C | 0 | 0.393 | 7.28 | 0.000 | 1.48 | 1.17 | 1.23 | -3.79 |
| D-C | 1 | 0.140 | 10.32 | 0.000 | 0.43 | 0.25 | 0.24 | -9.17 |
| D-C | 2 | 0.116 | 10.61 | 0.000 | 0.01 | 0.10 | 0.05 | -9.63 |
| D-C | 3 | 0.127 | 10.47 | 0.000 | 0.86 | 0.93 | 3.68 | -10.68 |
| D-C | 4 | 0.142 | 10.30 | 0.000 | 0.88 | 1.17 | 0.36 | -9.61 |
| D-AC | 0 | 0.823 | 2.12 | 0.090 | 2.47 | 1.40 | 2.70 | 6.09 |
| D-AC | 1 | 0.988 | 0.14 | 0.870 | 1.61 | 0.86 | 3.11 | 10.23 |
| D-AC | 2 | 0.946 | 0.65 | 0.570 | 1.74 | 1.02 | 4.41 | 8.80 |
| D-AC | 3 | 0.774 | 2.71 | 0.050 | 1.74 | 1.21 | 3.27 | 4.86 |
| D-AC | 4 | 0.127 | 10.48 | 0.000 | 0.00 | 0.00 | 0.00 | -9.30 |
| R-AC | 0 | 0.868 | 1.59 | 0.280 | 1.94 | 2.09 | 6.47 | 5.86 |
| R-AC | 1 | 0.912 | 1.06 | 0.460 | 1.84 | 1.31 | 4.15 | 7.89 |
| R-AC | 2 | 0.869 | 1.57 | 0.230 | 2.02 | 2.10 | 3.66 | 6.60 |
| R-AC | 3 | 0.957 | 0.52 | 0.610 | 1.97 | 1.23 | 3.16 | 9.27 |
| R-AC | 4 | 0.763 | 2.84 | 0.080 | 1.32 | 1.23 | 2.13 | 4.87 |

## Across-seed interception

| Method | Mean | SD | Median | IQR | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| D-A | 0.849 | 0.069 | 0.861 | 0.058 | [0.793, 0.900] |
| D-C | 0.184 | 0.118 | 0.140 | 0.015 | [0.123, 0.290] |
| D-AC | 0.732 | 0.349 | 0.823 | 0.172 | [0.420, 0.938] |
| R-AC | 0.874 | 0.072 | 0.869 | 0.044 | [0.814, 0.930] |

## RQ1 decision

D-A remains the frozen Stage 4 base controller. D-AC does not support H1: its paired mean interception difference versus D-A is -0.117, and one training seed collapsed. D-AC therefore remains an unstable exploratory result rather than the primary method. D-C remains weak, supporting the conclusion that relational actor structure—not the graph critic alone—is necessary. R-AC is reported as a direct comparator; the separate Stage 4.2 oracle diagnostic prevents interpreting its result as evidence that the reachability prior is causally beneficial.

## Training and inference diagnostics

| Method | Actor parameters | Critic parameters | Tail critic EV | Actor grad norm | Critic grad norm | Actor latency (ms) | Training wall time (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| D-A | 70164 | 48513 | 0.738 | 0.841 | 0.240 | 1.106 | 0.44 |
| D-C | 64516 | 45289 | 0.857 | 0.423 | 0.190 | 0.159 | 0.99 |
| D-AC | 70164 | 45289 | 0.793 | 0.830 | 0.226 | 1.099 | 0.59 |
| R-AC | 70420 | 45289 | 0.734 | 0.875 | 0.273 | 1.165 | 0.96 |

## Diagnostics and boundary

The table reports five-seed means. Per-seed parameter counts, tail explained variance and gradient norms, training wall time, and actor latency are archived in `outputs/stage4/stage41_statistics.json`.

Paired training-seed effects are the primary comparisons. Paired scenario effects are also archived as descriptive repeated observations; they are not treated as independent training replicates.

D-AC means distance-relation graph actor plus graph team critic. It is not called reachability-aware. No formal safety claim is made.
