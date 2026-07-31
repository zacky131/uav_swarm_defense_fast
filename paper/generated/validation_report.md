# Paper Number Validation Report

**Status:** PASS

Validation is read-only with respect to experiment artifacts. It does not train or evaluate a policy.

## Manuscript tables

| Table | LaTeX | CSV | Unmatched numeric cells |
|---|---|---|---:|
| ablation_results | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/ablation_results.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/ablation_results.csv` | 0 |
| environment | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/environment.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/environment.csv` | 0 |
| methods | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/methods.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/methods.csv` | 0 |
| ood_results | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/ood_results.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/ood_results.csv` | 0 |
| per_seed_statistics | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/per_seed_statistics.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/per_seed_statistics.csv` | 0 |
| primary_results | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/primary_results.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/primary_results.csv` | 0 |
| runtime_results | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/runtime_results.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/runtime_results.csv` | 0 |
| safety_results | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/safety_results.tex` | `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast/paper/tables/safety_results.csv` | 0 |

## Manuscript figures

| Figure | PDF | PNG | Provenance entries |
|---|---:|---:|---:|
| mission_safety_tradeoff | yes | yes | 14 |
| negative_results | yes | yes | 15 |
| ood_generalization | yes | yes | 24 |
| primary_interception | yes | yes | 21 |
| relation_graph_construction | yes | yes | 1 |
| runtime_comparison | yes | yes | 8 |
| seed_stability | yes | yes | 4 |
| system_overview | yes | yes | 1 |
| training_evaluation_protocol | yes | yes | 1 |

## Numeric claims

Validated `38` manuscript claim keys and `690` source-manifest entries.

| Claim key | Value | Source | Status |
|---|---:|---|---|
| `effects.distance_minus_deepsets.interception.difference_ci95_lower` | 0.21533333333333332 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `effects.distance_minus_deepsets.interception.difference_ci95_upper` | 0.6096666666666667 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `effects.distance_minus_deepsets.interception.difference_mean` | 0.38516666666666666 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `effects.distance_minus_hungarian.interception.difference_ci95_lower` | 0.29883333333333334 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `effects.distance_minus_hungarian.interception.difference_ci95_upper` | 0.34400416666666667 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `effects.distance_minus_hungarian.interception.difference_mean` | 0.3215 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `primary.f0_ippo_phaseb.interception_rate.mean` | 0.3088333333333333 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `primary.g2_relation_distance.interception_rate.ci95_lower` | 0.776 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `primary.g2_relation_distance.interception_rate.ci95_upper` | 0.899 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `primary.g2_relation_distance.interception_rate.mean` | 0.844 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `primary.s1_deepsets.interception_rate.mean` | 0.4588333333333333 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `safety.g2_relation_distance.collision_contact_time_seconds.mean` | 1.3676 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `safety.s1_deepsets.collision_contact_time_seconds.mean` | 0.6312000000000001 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `software_hardware.actor_parameter_count` | 70164 | `runs/stage3_relation_distance_final_seed0/manifest.json` | valid |
| `software_hardware.critic_parameter_count` | 48513 | `runs/stage3_relation_distance_final_seed0/manifest.json` | valid |
| `software_hardware.cuda_version` | 13.0 | `runs/stage3_relation_distance_final_seed0/manifest.json` | valid |
| `software_hardware.gpu` | NVIDIA GeForce RTX 5090 | `reports/stage3_preflight_audit.md` | valid |
| `software_hardware.package_version` | 0.3.0 | `runs/stage3_relation_distance_final_seed0/manifest.json` | valid |
| `software_hardware.torch_version` | 2.12.0+cu130 | `runs/stage3_relation_distance_final_seed0/manifest.json` | valid |
| `statistics.bootstrap_resamples` | 10000 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `statistics.paired_scenario_bootstrap_seed` | 360 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `statistics.paired_training_seed_interception_bootstrap_seed` | 330 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `statistics.primary_interception_bootstrap_seed` | 300 | `outputs/stage3/stage3_primary_statistics.json` | valid |
| `training.actor_learning_rate` | 0.0003 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.checkpoint_interval` | 100000 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.clip_coefficient` | 0.2 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.entropy_coefficient` | 0.01 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.evaluation_interval` | 50000 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.gae_lambda` | 0.95 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.gamma` | 0.99 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.max_gradient_norm` | 0.5 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.minimum_learning_rate` | 3e-05 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.num_envs` | 8 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.num_minibatches` | 8 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.rollout_steps` | 256 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.total_environment_steps` | 500000 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.update_epochs` | 5 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |
| `training.value_loss_coefficient` | 0.5 | `runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml` | valid |

## Missing artifacts and validation errors

- None.

## Manual TODO items

- Bibliographic metadata remains intentionally unresolved: TODO_REFERENCE_ATTENTION, TODO_REFERENCE_DEEPSETS, TODO_REFERENCE_GRAPH_NETWORKS, TODO_REFERENCE_IPPO, TODO_REFERENCE_MAPPO, TODO_REFERENCE_PPO, TODO_REFERENCE_REACHABILITY, TODO_REFERENCE_UAV_INTERCEPTION

## Access and seed checks

- Frozen sealed/OOD sources are present in the hashed read-only source inventory.
- Training seed is the primary learned-policy replicate.
- Three-seed graph-critic results remain explicitly exploratory.
- Confidence-interval endpoints are ordered.
- No training or evaluation command is called by this validator.
