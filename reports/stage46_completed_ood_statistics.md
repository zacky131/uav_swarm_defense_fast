# Completed Frozen Stage 4 OOD Statistics

The frozen reward-low distance-relation H0 method was evaluated with training
seeds 0–4. Each checkpoint was run on 100 Stage 4 OOD scenarios for each of
ten fixed-capacity/resource-event cases: 5,000 episodes total. Architecture,
resource matrix, and OOD partition were frozen before access. These results
cannot select Stage 4B methods or hyperparameters.

Values below are mean ± sample SD across the five training seeds.

| Case | Interception | Interceptions / active defender | Energy / interception | Active-defender time | Reserve time | Uncovered-threat time |
|---|---:|---:|---:|---:|---:|---:|
| 3 defenders / 8 attackers | 0.9113 ± 0.0414 | 2.4300 ± 0.1105 | 0.0401 ± 0.0024 | 182.63 ± 3.21 | 0 | 20.20 ± 4.69 |
| 4 / 12 | 0.9445 ± 0.0218 | 2.8335 ± 0.0653 | 0.0351 ± 0.0012 | 248.38 ± 3.97 | 0 | 23.70 ± 5.32 |
| 5 / 16 | 0.9569 ± 0.0233 | 3.0620 ± 0.0745 | 0.0330 ± 0.0007 | 312.23 ± 3.94 | 0 | 27.51 ± 7.38 |
| 6 / 24 | 0.9545 ± 0.0277 | 3.8180 ± 0.1107 | 0.0274 ± 0.0009 | 383.77 ± 3.64 | 0 | 39.05 ± 12.49 |
| 8 / 40 | 0.9593 ± 0.0250 | 4.7965 ± 0.1249 | 0.0223 ± 0.0009 | 522.16 ± 7.01 | 0 | 61.57 ± 19.99 |
| One failure, H0 | 0.8987 ± 0.0279 | 3.4127 ± 0.1038 | 0.0302 ± 0.0012 | 199.52 ± 2.65 | 0 | 32.11 ± 4.75 |
| One failure, switching | 0.6955 ± 0.0643 | 2.6461 ± 0.2432 | 0.0393 ± 0.0039 | 207.77 ± 2.83 | 0 | 7.51 ± 1.61 |
| Two failures, H0 | 0.7980 ± 0.0301 | 3.8913 ± 0.1408 | 0.0279 ± 0.0016 | 161.34 ± 1.30 | 0 | 47.22 ± 5.42 |
| Two failures, switching | 0.5628 ± 0.0564 | 2.7608 ± 0.2726 | 0.0401 ± 0.0059 | 165.82 ± 1.39 | 0 | 22.68 ± 1.98 |
| Late reserve activation | 0.9383 ± 0.0244 | 3.0650 ± 0.0821 | 0.0324 ± 0.0008 | 227.68 ± 3.20 | 41.92 ± 0.80 | 25.48 ± 5.15 |

The one-failure switching-minus-H0 paired training-seed effect is -0.2032
(SD 0.0440, median -0.2117, IQR 0.0358, 95% bootstrap interval
[-0.2360, -0.1678]). Across 500 paired scenarios it is -0.2032 with 95%
bootstrap interval [-0.2173, -0.1892].

The two-failure switching-minus-H0 paired training-seed effect is -0.2352
(SD 0.0518, median -0.2342, IQR 0.0608, 95% bootstrap interval
[-0.2732, -0.1943]). Across 500 paired scenarios it is -0.2352 with 95%
bootstrap interval [-0.2500, -0.2203].

Switching substantially reduces uncovered-threat time but sacrifices
interception, so it remains rejected. The frozen H0 baseline scales reasonably
over the tested fixed capacities, degrades under defender failures, and
benefits from late exogenous reserve activation. No result is claimed beyond
the tested capacity of 8 defenders and 40 attackers.

Per-seed access receipts are in `reports/stage46_ood_access_seed1.json` through
`seed4.json`; the original seed-0 receipt is `reports/stage46_ood_access.json`.
Raw episode metrics and the machine-readable five-seed aggregate are under
`outputs/stage4/`.

The SHA-256 values for seed summaries 0–4 are, respectively,
`6a8aeb4f712ba4c2e9786cfb743c43bc12b8f9163cc8fe8a85d673506aa5d718`,
`911b855b1f322db37cbde00eed80ab7a175738566eb263a78fa9f4bff35e2ac6`,
`52142e13369758b358c01824523345367347e0200784e02fe489e9a508635c11`,
`2c976d4727d95b78ba2bfe65a957341cff0f3c3685e11884ca38c3a9c92707ae`,
and
`2ecb6f2b0879990ab15a2c0219f6056f4ae65efc269d7a2264071ba4c00cc847`.
The completed aggregate is
`5ff3a0a929be97f190cec818039464890dc3f146ebb2841a1df49a282e1207c8`.
