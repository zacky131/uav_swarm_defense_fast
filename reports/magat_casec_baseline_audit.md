# MAGAT/CASEC baseline audit

Audit date: 2026-08-06. Implementation branch: `journal-baselines-magat-casec`. The frozen `stage3-v0.3.0` tag remains at `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`.

## Frozen reference and reused implementation

| Item | Reused source | Audited value |
|---|---|---|
| Distance relation actor | `src/uav_swarm_defense/networks/relation_actor.py` | typed ego/teammate/attacker/asset encoders; two `RelationUpdateBlock` layers |
| Padded local observations | `src/uav_swarm_defense/graph_learning/local_entities.py` | ego 14, 4 teammate slots × 12 plus masks, 20 attacker slots × 14 plus masks, asset summary 6; flattened dimension 372 |
| Generic relation features | `src/uav_swarm_defense/graph_learning/local_edges.py` | defender and attacker edge dimensions 8; invalid slots explicitly zeroed |
| Distance pruning | `src/uav_swarm_defense/graph_learning/pruning.py` | deterministic top-k, lower slot breaks exact ties |
| DeepSets reference | `src/uav_swarm_defense/networks/deepsets_actor.py` | masked type-specific set pooling |
| M2 critic | `src/uav_swarm_defense/networks/mappo_critics.py`, selected by `src/uav_swarm_defense/algorithms/mappo.py` | centralized 248→128→128→1 team value; 48,513 parameters |
| PPO trainer | `src/uav_swarm_defense/algorithms/ippo.py`, `src/uav_swarm_defense/learning/trainer.py` | clipped squashed-Gaussian PPO, pre-tanh likelihood evaluation, GAE, deterministic minibatch shuffling |
| Checkpoint rule | `src/uav_swarm_defense/learning/checkpoint_selection.py` and reference YAML | constrained; collision-contact fraction ≤0.02, boundary-contact fraction ≤0.05; maximize interception, then minimize collision starts and boundary entries, then earlier step |
| Statistics | `src/uav_swarm_defense/evaluation/statistics.py` | episode means within training seed; training seed is replicate; 10,000-resample percentile bootstrap |
| Table 15 generation | `scripts/paper/build_paper_tables.py` | primary source `outputs/stage3/five_seed_completion/stage3_primary_statistics.json`; current generated table `paper/tables/primary_results.csv` |
| Safety metrics | `src/uav_swarm_defense/envs/metrics.py`, `src/uav_swarm_defense/envs/parallel_env.py` | collision starts/contact, collision episodes, minimum separation, boundary exposure, energy, return, interception, penetration |
| Runtime measurement | `src/uav_swarm_defense/evaluation/inference_benchmark.py`, `src/uav_swarm_defense/evaluation/checkpoint_evaluator.py` | synchronized CUDA timing and per-episode deterministic actor latency |

## Exact reused Stage 3 protocol

The reference learning configuration is `configs/learning/stage3_relation_distance.yaml` (SHA-256 `f7fbe63d4f13d3edb9ee76f86bcb6dd6c55dcefa46123ed5b4d1c4776c3055bf`). The new YAML files copy its values except for `actor_encoder`; CASEC additionally activates the documented auxiliary coefficient.

- Algorithm/critic: MAPPO with `m2_team_value` and team-value variant.
- Curriculum bridge: `configs/stage2/fixed_layout_mixed_curriculum.yaml`, 200,000 environment transitions, SHA-256 `38bedbded5cce1f3b0cebd092d035d3dfc51239b3ebb21707977b904bd8c641d`.
- Main four-defender phase: `configs/stage2/fixed_team_multi_wave.yaml`, 500,000 environment transitions, SHA-256 `a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16`.
- Training seeds: 0, 1, 2, 3, 4.
- Parallel environments / rollout / minibatches / epochs: 8 / 256 / 8 / 5. One full rollout contains 2,048 environment transitions before active-agent flattening.
- Optimizer: separate Adam actor and critic optimizers, learning rates 3e-4 annealed to 3e-5, epsilon 1e-5; schedule and optimizers restart on curriculum transfer.
- PPO/GAE: clip 0.2, value clip 0.2, gamma 0.99, lambda 0.95, entropy coefficient 0.01, value coefficient 0.5, maximum gradient norm 0.5, normalized advantages.
- Actor dimensions: entity embedding 40, edge embedding 32, two message layers, four attention heads, 128-unit actor head, two-dimensional continuous action, distance top-k 2.
- Validation: 50 episodes every 50,000 transitions using `configs/evaluation/stage3_validation_seeds.json`, SHA-256 `6d77e7c2398fd04d6e9fb596433651352ac8bd6926ca3594c4c8bedccea68b91`.
- Frozen common test: 100 episodes using `configs/evaluation/stage3_sealed_test_seeds.json`, SHA-256 `5140f107c7edb513b36fdfbcc258319da8ea83dde6f1d77a877ea788fa186a0f`.
- Checkpoints every 100,000 transitions; select `best_mission.pt` by the constrained validation rule.

The trainer reads the final seed manifest only to enforce disjoint partitions; final episodes are never rolled out during training or checkpoint selection. Because prior final results are already known, the new evaluation is called a **frozen common test protocol**, not a newly untouched sealed test.

## New actor-only differences

MAGAT-inspired PPO uses all valid local generic relations and masked, typed, four-head soft attention from the ego query. It adds no observation, critic, imitation, planner, shield, or reward term. Its actor has 65,124 parameters, 7.2% fewer than the 70,164-parameter Distance Relation actor.

CASEC-inspired sparse PPO builds typed eight-dimensional pair embeddings, evaluates a shared proxy on a dynamically generated bank of zero, axial, and normalized diagonal probes, ranks relations by population variance, and uses the existing `RelationUpdateBlock` after selecting top-k=2 separately for teammate and attacker relations, exactly matching Distance Relation's degree rule. The asset summary remains unpruned in both actors. The auxiliary decomposed estimate is fitted to the stopped-gradient normalized PPO advantage with coefficient 0.05. This was chosen conservatively before any full run; no hyperparameter search or frozen-test result is used. Its actor has 72,902 parameters, 3.9% more than Distance Relation.

No old method is scheduled by the new training or evaluation scripts. Full training is intentionally not launched by this implementation task.
