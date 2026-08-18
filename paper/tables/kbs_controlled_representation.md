| method | knowledge_relevance_mechanism | interception_mean | SD | 95%_CI | perfect_defense | collision_contact_s | actor_parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Flat-M2-Curriculum-Matched | none / ordered vector | 0.161 | 0.052 | [0.130, 0.207] | 0.000 | 1.038 | 64516 |
| DeepSets | independent entity pooling | 0.459 | 0.191 | [0.288, 0.571] | 0.004 | 0.631 | 29428 |
| Distance without derived threat features | fixed distance top-k; derived fields zeroed | 0.722 | 0.138 | [0.600, 0.812] | 0.064 | 1.444 | 70164 |
| Distance Relation | fixed distance top-k | 0.844 | 0.077 | [0.776, 0.899] | 0.200 | 1.368 | 70164 |
| Reachability Top-k | analytical reachability score | 0.546 | 0.394 | [0.251, 0.841] | 0.090 | 1.061 | 70420 |
| MAGAT-inspired PPO | learned soft relevance | 0.576 | 0.353 | [0.300, 0.852] | 0.184 | 3.170 | 65124 |
| CASEC-inspired sparse PPO | learned hard top-k relevance | 0.374 | 0.327 | [0.126, 0.626] | 0.026 | 1.270 | 72902 |
