# KBS final method freeze

- branch: kbs-final-strengthening
- repository base commit: 2e23ab8d661eb77d543045ad805174759e0f4c17
- worktree dirty at freeze: true
- training seeds: 0, 1, 2, 3, 4
- checkpoint selection: frozen selected best_mission.pt files
- policy tuning after confirmatory access: prohibited

The repository contains earlier uncommitted research-stage changes. Consequently, the
freeze identifies every method-defining config and checkpoint by SHA-256 rather than
pretending that the base Git commit alone reconstructs the working tree.

| Method | Seed | Actor parameters | Config | Config SHA-256 | Checkpoint | Checkpoint SHA-256 |
|---|---:|---:|---|---|---|---|
| Flat-M2-Curriculum-Matched | 0 | 64516 | configs/kbs/flat_m2.yaml | 97b1f72478f43a072c61ae4173e39cac2e9519e35bdc7f092df2536a98eb8afd | runs/kbs_flat_m2_final_seed0/checkpoints/best_mission.pt | eba572f54c81e65438f6c249fc985d322d3285f25dbdb132b24a352bd86fbfc0 |
| Flat-M2-Curriculum-Matched | 1 | 64516 | configs/kbs/flat_m2.yaml | 97b1f72478f43a072c61ae4173e39cac2e9519e35bdc7f092df2536a98eb8afd | runs/kbs_flat_m2_final_seed1/checkpoints/best_mission.pt | 57d3c6ef3a204733bf34c661aaf44c405b89c646964ec383c4b12a34bcc00a4d |
| Flat-M2-Curriculum-Matched | 2 | 64516 | configs/kbs/flat_m2.yaml | 97b1f72478f43a072c61ae4173e39cac2e9519e35bdc7f092df2536a98eb8afd | runs/kbs_flat_m2_final_seed2/checkpoints/best_mission.pt | bd26e3fbb28c8e5a5248c9d70ae37d2b3a55e6755485581b491afb5458ccd53a |
| Flat-M2-Curriculum-Matched | 3 | 64516 | configs/kbs/flat_m2.yaml | 97b1f72478f43a072c61ae4173e39cac2e9519e35bdc7f092df2536a98eb8afd | runs/kbs_flat_m2_final_seed3/checkpoints/best_mission.pt | d9f18198cb38afc16f219ce143f06aa11c393923e2946c2408792d09b908112d |
| Flat-M2-Curriculum-Matched | 4 | 64516 | configs/kbs/flat_m2.yaml | 97b1f72478f43a072c61ae4173e39cac2e9519e35bdc7f092df2536a98eb8afd | runs/kbs_flat_m2_final_seed4/checkpoints/best_mission.pt | 8e3c81e140731bdfb633ea197af170dc79de9c8e779d8296736a7e55294ba31f |
| DeepSets | 0 | 29428 | configs/learning/stage3_deepsets.yaml | 70724044f539dbce0e913ba7fa22d20f9e066a96bddf980b3a02f906ee9cf315 | runs/stage3_deepsets_final_seed0/checkpoints/best_mission.pt | f5e13dc6c2cd4beb38a2d94a383163398e86298b05524cda4a067f781d0620c6 |
| DeepSets | 1 | 29428 | configs/learning/stage3_deepsets.yaml | 70724044f539dbce0e913ba7fa22d20f9e066a96bddf980b3a02f906ee9cf315 | runs/stage3_deepsets_final_seed1/checkpoints/best_mission.pt | 240fceafbf59900ff8e9bc8195ffbccf0a08b23c232268ab2f379babad56e457 |
| DeepSets | 2 | 29428 | configs/learning/stage3_deepsets.yaml | 70724044f539dbce0e913ba7fa22d20f9e066a96bddf980b3a02f906ee9cf315 | runs/stage3_deepsets_final_seed2/checkpoints/best_mission.pt | 4da6ba8c893d9ed3f04bd19ad2b5a3cb890d13af66208b1b41c7b81fb9a5a32f |
| DeepSets | 3 | 29428 | configs/learning/stage3_deepsets.yaml | 70724044f539dbce0e913ba7fa22d20f9e066a96bddf980b3a02f906ee9cf315 | runs/stage3_deepsets_final_seed3/checkpoints/best_mission.pt | da4e8026e58565ddfd37bd82450df2bd09ae7b329fb3a270b2df3ffa5156a6c9 |
| DeepSets | 4 | 29428 | configs/learning/stage3_deepsets.yaml | 70724044f539dbce0e913ba7fa22d20f9e066a96bddf980b3a02f906ee9cf315 | runs/stage3_deepsets_final_seed4/checkpoints/best_mission.pt | 7833fd88a9e04ebb2e68970e578153dbe02177447b9c4e103e02bb02c3845e1a |
| Distance without derived threat features | 0 | 70164 | configs/kbs/distance_geometry_only_m2.yaml | 57da69fec9907d78d72690617e780541f48c579fa675d55f2f4f44c08b2f0f56 | runs/kbs_distance_geometry_only_final_seed0/checkpoints/best_mission.pt | a8d2fcd34fac639a0b1cb0d2d76a630ae9adeec8869e55c029c3e9e7aecc377a |
| Distance without derived threat features | 1 | 70164 | configs/kbs/distance_geometry_only_m2.yaml | 57da69fec9907d78d72690617e780541f48c579fa675d55f2f4f44c08b2f0f56 | runs/kbs_distance_geometry_only_final_seed1/checkpoints/best_mission.pt | 1202b92f3146685b422a2aaba2327f43f64f900f5dbbba2fc4d266f097579918 |
| Distance without derived threat features | 2 | 70164 | configs/kbs/distance_geometry_only_m2.yaml | 57da69fec9907d78d72690617e780541f48c579fa675d55f2f4f44c08b2f0f56 | runs/kbs_distance_geometry_only_final_seed2/checkpoints/best_mission.pt | 168df32349ca74e5c561bc27a410c4c896ffd62e0974eeb44d67339112960ec5 |
| Distance without derived threat features | 3 | 70164 | configs/kbs/distance_geometry_only_m2.yaml | 57da69fec9907d78d72690617e780541f48c579fa675d55f2f4f44c08b2f0f56 | runs/kbs_distance_geometry_only_final_seed3/checkpoints/best_mission.pt | 6aa7a8111935d2916ea9e8bfb4829113891cc3460a0e3c860c8d936053f5db02 |
| Distance without derived threat features | 4 | 70164 | configs/kbs/distance_geometry_only_m2.yaml | 57da69fec9907d78d72690617e780541f48c579fa675d55f2f4f44c08b2f0f56 | runs/kbs_distance_geometry_only_final_seed4/checkpoints/best_mission.pt | 92cb998ba01b72df868f5da0df4f2175557394e532c9ee21a9ccd7984daad2d9 |
| Distance Relation | 0 | 70164 | configs/learning/stage3_relation_distance.yaml | f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf | runs/stage3_relation_distance_final_seed0/checkpoints/best_mission.pt | 2ba37a57d3f36673e434d05685a547e419d3117270453cbbab09f6a4998da94e |
| Distance Relation | 1 | 70164 | configs/learning/stage3_relation_distance.yaml | f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf | runs/stage3_relation_distance_final_seed1/checkpoints/best_mission.pt | 3d8fb0b5881111e2033a82c6361424e6c1660dc619db133607fb704ab58f260b |
| Distance Relation | 2 | 70164 | configs/learning/stage3_relation_distance.yaml | f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf | runs/stage3_relation_distance_final_seed2/checkpoints/best_mission.pt | 1e787d51eefffd2204e01ad2a8f7edf1d850131c89fd7ea68f8766fd2e008f45 |
| Distance Relation | 3 | 70164 | configs/learning/stage3_relation_distance.yaml | f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf | runs/stage3_relation_distance_final_seed3/checkpoints/best_mission.pt | a70ae7d5a7a9afe4cfe56522de2d07bedde7971c9e6876a45e25aa28a90074ae |
| Distance Relation | 4 | 70164 | configs/learning/stage3_relation_distance.yaml | f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf | runs/stage3_relation_distance_final_seed4/checkpoints/best_mission.pt | e9711b9ffb726ad8344c5018ab85dcd01615ff47180cf71600e9c7047bb1fe4e |
| Reachability Top-k | 0 | 70420 | configs/learning/stage3_reachability_topk.yaml | 340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35 | runs/stage3_reachability_topk_final_seed0/checkpoints/best_mission.pt | 6991d37a3ce397865bc923d9432d430209590b662883968973c4e6435066bd2a |
| Reachability Top-k | 1 | 70420 | configs/learning/stage3_reachability_topk.yaml | 340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35 | runs/stage3_reachability_topk_final_seed1/checkpoints/best_mission.pt | 7d8417d8de89ce00c0486fbe514635ef5f882d723e98f73850d0cc287bc9a25b |
| Reachability Top-k | 2 | 70420 | configs/learning/stage3_reachability_topk.yaml | 340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35 | runs/stage3_reachability_topk_final_seed2/checkpoints/best_mission.pt | 2d6bb8b9c01342e0d0a6073f7d2e835f1e7152153caf1810bf07c30ef8c6ef66 |
| Reachability Top-k | 3 | 70420 | configs/learning/stage3_reachability_topk.yaml | 340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35 | runs/stage3_reachability_topk_final_seed3/checkpoints/best_mission.pt | 8d25df3aeec5ac6ce103826d94e45742fc07cf5eba040de8b6ce536e3d5624ac |
| Reachability Top-k | 4 | 70420 | configs/learning/stage3_reachability_topk.yaml | 340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35 | runs/stage3_reachability_topk_final_seed4/checkpoints/best_mission.pt | d2c8ac7e81eff29a1e390dc404a5a60d026a4c6ffa004aa9657bf49efec424c8 |
| MAGAT-inspired PPO | 0 | 65124 | configs/baselines/magat_inspired_ppo.yaml | b2908a3e8b128a95b7e7e6f1bdeecdfdaac7dd054ebea040298f9d567aad6223 | runs/stage3_magat_inspired_final_seed0/checkpoints/best_mission.pt | dca31366c33c48522437bab2d063b9d0a299f22b8911b350aed49a6fb08acf6f |
| MAGAT-inspired PPO | 1 | 65124 | configs/baselines/magat_inspired_ppo.yaml | b2908a3e8b128a95b7e7e6f1bdeecdfdaac7dd054ebea040298f9d567aad6223 | runs/stage3_magat_inspired_final_seed1/checkpoints/best_mission.pt | 373418bd4a32e9f7d54d5bd1c505057c13ea3ccd1ceb7eda6f9f2c7276e6095b |
| MAGAT-inspired PPO | 2 | 65124 | configs/baselines/magat_inspired_ppo.yaml | b2908a3e8b128a95b7e7e6f1bdeecdfdaac7dd054ebea040298f9d567aad6223 | runs/stage3_magat_inspired_final_seed2/checkpoints/best_mission.pt | 3357f43fa5b66428d28d50f8f2ea733afb24932f0bd3d93e6ef6f94dc1000ac2 |
| MAGAT-inspired PPO | 3 | 65124 | configs/baselines/magat_inspired_ppo.yaml | b2908a3e8b128a95b7e7e6f1bdeecdfdaac7dd054ebea040298f9d567aad6223 | runs/stage3_magat_inspired_final_seed3/checkpoints/best_mission.pt | 98c6f1d850f325fd1296cf965277c644c101070f961b498464d3c48570fa8256 |
| MAGAT-inspired PPO | 4 | 65124 | configs/baselines/magat_inspired_ppo.yaml | b2908a3e8b128a95b7e7e6f1bdeecdfdaac7dd054ebea040298f9d567aad6223 | runs/stage3_magat_inspired_final_seed4/checkpoints/best_mission.pt | ec0491070c17262bca0b95138c6489665f2fdab279396cde4af4f02310fc87d4 |
| CASEC-inspired sparse PPO | 0 | 72902 | configs/baselines/casec_inspired_sparse_ppo.yaml | 8793bf1de8924ea7a5348242e1bdd04ab249f8b67a24ec0299fe2940e23cff6a | runs/stage3_casec_inspired_final_seed0/checkpoints/best_mission.pt | a24173398cb98a2981b99ca8bf560063642f491fb04fe7a4768573a7eda32b80 |
| CASEC-inspired sparse PPO | 1 | 72902 | configs/baselines/casec_inspired_sparse_ppo.yaml | 8793bf1de8924ea7a5348242e1bdd04ab249f8b67a24ec0299fe2940e23cff6a | runs/stage3_casec_inspired_final_seed1/checkpoints/best_mission.pt | f4861ffbc0246f013968580a63a75b4b2731494b1326246e81e3e067f9c771e2 |
| CASEC-inspired sparse PPO | 2 | 72902 | configs/baselines/casec_inspired_sparse_ppo.yaml | 8793bf1de8924ea7a5348242e1bdd04ab249f8b67a24ec0299fe2940e23cff6a | runs/stage3_casec_inspired_final_seed2/checkpoints/best_mission.pt | 40eb933ede1b7feaec0f29da647fd1d3b19a1790a69714920954d7e90cd8042d |
| CASEC-inspired sparse PPO | 3 | 72902 | configs/baselines/casec_inspired_sparse_ppo.yaml | 8793bf1de8924ea7a5348242e1bdd04ab249f8b67a24ec0299fe2940e23cff6a | runs/stage3_casec_inspired_final_seed3/checkpoints/best_mission.pt | 7a20cf46f8897a8ec4ff1c79ceb9090b06c4f3c9ad5fd2cce107db378a2a96ef |
| CASEC-inspired sparse PPO | 4 | 72902 | configs/baselines/casec_inspired_sparse_ppo.yaml | 8793bf1de8924ea7a5348242e1bdd04ab249f8b67a24ec0299fe2940e23cff6a | runs/stage3_casec_inspired_final_seed4/checkpoints/best_mission.pt | 2b8224cd597e9f2abd4f065fcb5ab9bb0df1cc8909d5c7eba86736915b55d714 |

## Scripted comparator

Hungarian assignment is frozen as the repository assignment policy created by
uav_swarm_defense.policies.base.create_policy; it has no learned checkpoint.

## Freeze rule

Confirmatory and OOD results may change the paper interpretation but must not change
these configs, checkpoints, observation schemas, reward weights, or selection rules.
