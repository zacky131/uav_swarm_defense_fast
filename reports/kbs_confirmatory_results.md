# Untouched confirmatory results

Training seed is the independent replicate; scenario-paired differences below are descriptive.

| method | seed_0 | seed_1 | seed_2 | seed_3 | seed_4 | mean | sample_SD | median | IQR | 95%_CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Flat-M2-Curriculum-Matched | 0.1279 | 0.1596 | 0.1558 | 0.1294 | 0.2546 | 0.1655 | 0.0519 | 0.1558 | 0.0302 | [0.1341, 0.2105] |
| DeepSets | 0.5794 | 0.5340 | 0.1190 | 0.5931 | 0.4542 | 0.4559 | 0.1960 | 0.5340 | 0.1252 | [0.2808, 0.5758] |
| Distance without derived threat features | 0.8002 | 0.5188 | 0.7115 | 0.7850 | 0.8565 | 0.7344 | 0.1312 | 0.7850 | 0.0887 | [0.6248, 0.8197] |
| Distance Relation | 0.8371 | 0.8577 | 0.9427 | 0.7356 | 0.8708 | 0.8488 | 0.0747 | 0.8577 | 0.0338 | [0.7845, 0.9046] |
| Reachability Top-k | 0.1094 | 0.8046 | 0.8375 | 0.8577 | 0.1190 | 0.5456 | 0.3943 | 0.8046 | 0.7185 | [0.2522, 0.8390] |
| MAGAT-inspired PPO | 0.5500 | 0.1321 | 0.3517 | 0.9027 | 0.9550 | 0.5783 | 0.3530 | 0.5500 | 0.5510 | [0.3035, 0.8531] |
| CASEC-inspired sparse PPO | 0.6498 | 0.7904 | 0.1185 | 0.1163 | 0.1992 | 0.3748 | 0.3208 | 0.1992 | 0.5312 | [0.1338, 0.6279] |
| Hungarian | not applicable | not applicable | not applicable | not applicable | not applicable | 0.5248 | not applicable | 0.5000 | 0.0833 | not applicable (scripted policy) |

## Descriptive paired-scenario differences

- Distance - DeepSets: 0.3929 [scenario-difference 2.5/97.5 percentiles 0.2496, 0.5337]
- Distance - MAGAT-inspired PPO: 0.2705 [scenario-difference 2.5/97.5 percentiles 0.1333, 0.4000]
- Distance - CASEC-inspired sparse PPO: 0.4740 [scenario-difference 2.5/97.5 percentiles 0.3167, 0.6000]
- Distance - Reachability Top-k: 0.3032 [scenario-difference 2.5/97.5 percentiles 0.1667, 0.4333]
- Distance - Flat-M2-Curriculum-Matched: 0.6833 [scenario-difference 2.5/97.5 percentiles 0.5500, 0.8167]
