# Stage 2.7 Fixed-Layout Bridge Difficulty

The five heuristic policies were evaluated deterministically on the same 50
scenario seeds (`5200`–`5249`). These calibration seeds are separate from the
bridge validation and held-out bridge test partitions.

| Policy | Interception mean ± SD | Bootstrap 95% CI | Penetrations | Collisions | Perfect defense | Energy | Duration (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random | 0.220 ± 0.170 | [0.173, 0.270] | 4.68 | 5.94 | 0.00 | 0.1077 | 25.70 |
| Nearest attacker | 0.617 ± 0.113 | [0.587, 0.650] | 2.30 | 250.62 | 0.00 | 0.1303 | 25.12 |
| Earliest penetration | 0.723 ± 0.137 | [0.683, 0.760] | 1.66 | 61.56 | 0.06 | 0.1323 | 22.45 |
| Reachability greedy | 0.620 ± 0.139 | [0.583, 0.660] | 2.28 | 281.76 | 0.04 | 0.1301 | 24.85 |
| Hungarian assignment | 0.583 ± 0.113 | [0.553, 0.617] | 2.50 | 3.20 | 0.02 | 0.1216 | 25.62 |

## Additional safety and efficiency observations

| Policy | Minimum defender separation | Boundary violations | Distance traveled |
|---|---:|---:|---:|
| Random | 3.349 | 195.24 | 350.33 |
| Nearest attacker | 0.006 | 4.56 | 585.35 |
| Earliest penetration | 0.152 | 5.90 | 597.30 |
| Reachability greedy | 0.014 | 3.76 | 583.05 |
| Hungarian assignment | 3.193 | 95.12 | 473.52 |

## Interpretation

The bridge has meaningful headroom: random is poor, heuristic interception
ranges from 0.583 to 0.723, and no heuristic is near a perfect-defense ceiling.
The results also expose the intended safety trade-off. Earliest-penetration is
the strongest interception heuristic, while assignment has dramatically fewer
collisions. Consequently Stage 2.7 checkpoint selection uses the configured
mission score rather than interception alone.

Raw paired episodes and machine-readable summaries are retained under
`outputs/stage27/bridge_difficulty/`.
