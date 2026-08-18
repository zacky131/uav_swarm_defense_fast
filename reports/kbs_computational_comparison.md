# KBS computational comparison

All latencies are synchronized total actor-call p50 values. Padded dense tensors remain in use, so logical pruning is not claimed as sparse-compute acceleration.

Rollout throughput is the median logged final-phase environment throughput across all updates and five seeds. It includes simulator, vectorization, and rollout overhead and is not a controlled actor-speed benchmark.

| method | actor_params | critic_params | CPU_b1_us | CPU_b4_us | CUDA_b1_us | CUDA_b4_us | CUDA_peak_MB | rollout_env_steps_s | candidate_relations | retained_or_weighted |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DeepSets | 29428 | 48513 | 84.7 | 103.2 | 233.5 | 252.9 | 46.9 | 522.6 | not explicit | not explicit |
| Distance Relation | 70164 | 48513 | 350.9 | 418.1 | 888.5 | 929.8 | 62.8 | 508.6 | 24 | at most 4 + context |
| MAGAT-inspired PPO | 65124 | 48513 | 427.2 | 512.4 | 1025.6 | 1076.3 | 64.6 | 654.2 | 24 + context | all valid weighted |
| CASEC-inspired sparse PPO | 72902 | 48513 | 499.2 | 597.8 | 1219.1 | 1240.8 | 64.0 | 635.4 | 24 | at most 4 + context |
