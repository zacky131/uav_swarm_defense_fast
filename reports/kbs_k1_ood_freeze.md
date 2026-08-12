# Frozen k=1 OOD protocol

- Branch: `kbs-final-two-issues`
- Source commit at freeze: `2e23ab8d661eb77d543045ad805174759e0f4c17`
- Actor: `relation_distance`, one nearest relation per semantic type
- Training seeds: `0, 1, 2, 3, 4`
- Actor parameters: `70164`
- OOD seed manifest: `configs/evaluation/stage3_ood_test_seeds.json` (`d5109ad984749ffec8706aee14ad702460b35e78ab0b83fdf2d6050bb36c0255`)
- No retraining or actor top-k override is permitted.

## Selected checkpoints

| seed | checkpoint | SHA-256 |
|---:|---|---|
| 0 | `runs/kbs_topk_k1_final_seed0/checkpoints/best_mission.pt` | `9b09549b3b51dd1a1a37a9dd2f761c6739e10995fefa76dca553eeb593663da1` |
| 1 | `runs/kbs_topk_k1_final_seed1/checkpoints/best_mission.pt` | `e33f309d516f9a86cb38946abe061386243634affbebf690778be0f0efb0ed62` |
| 2 | `runs/kbs_topk_k1_final_seed2/checkpoints/best_mission.pt` | `93339de7c47d1438cb9dd01d5f58471a775195ea6ce54b342f20c2ef881254d8` |
| 3 | `runs/kbs_topk_k1_final_seed3/checkpoints/best_mission.pt` | `314348984e68d022fcfe99100cdd4da97c22c214c19d08596673c83ec530050d` |
| 4 | `runs/kbs_topk_k1_final_seed4/checkpoints/best_mission.pt` | `0af32282de3d044afbc5b919c0acf87891d8bf75c1f0127253a0a944064c2d8d` |

## Exact OOD configurations

| configuration | file | SHA-256 |
|---|---|---|
| ood_population_3d8a | `configs/stage3/ood_population_3d8a.yaml` | `2d278209041480eda204364ee06ed31d008c29dbab536176e8710b12e3ab05fe` |
| ood_population_5d16a | `configs/stage3/ood_population_5d16a.yaml` | `091d264280f4c1f20a0d0e481044f3ca9547969939d8de09ae7099710763f6c6` |
| ood_population_6d24a | `configs/stage3/ood_population_6d24a.yaml` | `f161dde04f7888ec6c1f5a322a4b4f81427de368f85fb18c896ef67477273162` |
| ood_population_8d40a | `configs/stage3/ood_population_8d40a.yaml` | `f2bd4bd7547de7e106d88cd7266b86caa7a93c2a8b586a408ac4f6d870955f01` |
| ood_dynamics | `configs/stage3/ood_dynamics.yaml` | `6031bf5f6f5b4d56c44baaba2f889faa23507bfba036c0bb3cc0a56f6d421714` |
| ood_attacker_strategies | `configs/stage3/ood_attacker_strategies.yaml` | `fe7523c73ac3ea1e2e65a81ce7703e97d1180f30768ee0b982ddbb90e05a7d35` |
| ood_sector_concentration | `configs/stage3/ood_sector_concentration.yaml` | `dddee7af6596713db3ae7203bda054e4d4d6b2c57b682ada3f7f18ec52ebd304` |
| ood_staggered_decoys_robustness | `configs/stage3/ood_staggered_decoys_robustness.yaml` | `c677cc7d951e8d4ed5352671e21f2cf56edf4f05d63167db7c34ce266ab81f32` |
