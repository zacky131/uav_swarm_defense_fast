# Objective qualitative scenario selection

This selection was computed only from pre-existing scalar common-test outcomes before any trajectory trace was loaded or plotted.

- Checkpoint rule: training seed 0 for k1, k2, and all-valid.
- Scenario rule: minimum sum of absolute per-method episode deviations from each seed-0 policy's 100-scenario common-test mean; lowest scenario seed breaks ties.
- Selected scenario seed: `6250` (manifest index `50`).
- Representativeness score: `0.020833333`.
- Snapshot rule: 25%, 50%, and 75% of resolved episode transitions.
- Trajectory artifacts present before selection: `false`.

| Method | Seed-0 common mean | Selected-scenario outcome | Checkpoint SHA-256 |
|---|---:|---:|---|
| k1 | 0.989166667 | 1.000000000 | `9b09549b3b51dd1a1a37a9dd2f761c6739e10995fefa76dca553eeb593663da1` |
| k2 | 0.832500000 | 0.833333333 | `2ba37a57d3f36673e434d05685a547e419d3117270453cbbab09f6a4998da94e` |
| all_valid | 0.824166667 | 0.833333333 | `403e76787ad9bc69c8ac0ab3a7b47e95e5002b376cd1e4c79c3216d86accf6e6` |
