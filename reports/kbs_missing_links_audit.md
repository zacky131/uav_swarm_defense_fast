# KBS missing-links audit

Audit date: 2026-08-10. Branch: `kbs-missing-links`. Parent commit: `fa51463ccda33c468f8dc3c72bcc5b417ca07fb9`. This audit records repository state before any new full KBS run. Existing checkpoints and result artifacts were not modified.

## Canonical reusable protocol

The strict reference is `configs/learning/stage3_relation_distance.yaml` with bridge environment `configs/stage2/fixed_layout_mixed_curriculum.yaml` and final environment `configs/stage2/fixed_team_multi_wave.yaml`.

- Curriculum: 200,000 bridge transitions followed by 500,000 fixed-team transitions.
- Transfer: actor and critic weights transfer; optimizer states, PPO update counter, and learning-rate schedule restart.
- Training seeds: 0--4.
- PPO: eight environments, 256 rollout steps, eight minibatches, five epochs, actor/critic learning rate 0.0003 annealed to 0.00003, Adam epsilon 0.00001, clip/value clip 0.2, gamma 0.99, GAE lambda 0.95, entropy coefficient 0.01, value coefficient 0.5, gradient norm 0.5.
- Validation: 50 episodes from `configs/evaluation/stage3_validation_seeds.json` every 50,000 transitions.
- Selection: collision-contact fraction at most 0.02 and boundary-contact fraction at most 0.05; maximize mean interception, then minimize collision starts and boundary entries, then prefer the earlier step.
- Common test: 100 scenarios from `configs/evaluation/stage3_sealed_test_seeds.json` after checkpoint freezing.
- OOD: 100 scenarios from `configs/evaluation/stage3_ood_test_seeds.json` for each of eight existing Stage 3 configurations.
- Statistics: episode means within training seed; training seed is the replicate; 10,000-resample percentile bootstrap.

The machine-readable consolidation is `configs/kbs_canonical_protocol.yaml`.

## Existing implementation

| Component | Repository source | Audited implementation |
|---|---|---|
| Distance Relation actor | `src/uav_swarm_defense/networks/relation_actor.py`, `graph_learning/local_edges.py`, `graph_learning/pruning.py` | typed ego/teammate/attacker/context encoders; generic 8-D edges; two message blocks; deterministic distance top-k=2 separately by entity type |
| DeepSets | `src/uav_swarm_defense/networks/deepsets_actor.py` | masked type-specific entity encoding and invariant pooling |
| MAGAT-inspired PPO | `src/uav_swarm_defense/networks/magat_relation_actor.py` | ego-query four-head soft attention over valid typed local relations; M2 critic |
| CASEC-inspired sparse PPO | `src/uav_swarm_defense/networks/casec_sparse_relation_actor.py` | action-probe variance score; learned top-k=2 separately by type; auxiliary proxy loss coefficient 0.05; M2 critic |
| M2 critic | `src/uav_swarm_defense/networks/mappo_critics.py` | centralized 248-to-128-to-128-to-1 team value, 48,513 parameters |
| Graph critic | `src/uav_swarm_defense/networks/graph_critic.py` | centralized entity graph team value |
| Flat actors | `src/uav_swarm_defense/networks/actor.py`, `actor_factory.py` | fixed 372-D local observation MLP and shared squashed-Gaussian head |
| Reachability relation | `relation_actor.py`, `graph_learning/local_edges.py` | observed reachability quantities placed on 12-D attacker edges |
| Reachability top-k | same | reachability/urgency/distance selection score with deterministic top-k |
| PPO trainer | `algorithms/ippo.py`, `algorithms/mappo.py`, `learning/trainer.py` | pre-tanh squashed likelihood, GAE with truncation bootstrap, active-agent masking, deterministic minibatch seed splits |
| Checkpoint selection | `learning/checkpoint_selection.py` | constrained validation selection described above |
| Metrics/statistics | `envs/metrics.py`, `evaluation/statistics.py` | mission, safety, timing, seed-level descriptive and bootstrap statistics |
| Paper generation | `scripts/paper/` | source inventory, generated tables/figures, numeric claim validation |

## Valid reusable five-seed evidence

The following already have five selected checkpoints and common-test results and must not be retrained for this task:

- DeepSets: `runs/stage3_deepsets_final_seed0..4`.
- Distance Relation + M2: `runs/stage3_relation_distance_final_seed0..4`.
- Reachability Relation: `runs/stage3_reachability_final_seed0..4`.
- Reachability Top-k: `runs/stage3_reachability_topk_final_seed0..4`.
- MAGAT-inspired PPO: `runs/stage3_magat_inspired_final_seed0..4`.
- CASEC-inspired sparse PPO: `runs/stage3_casec_inspired_final_seed0..4`.
- Flat actor + graph critic: Stage 3 seeds 0--2 plus the documented post-hoc seeds 3--4 merged into `outputs/stage3/five_seed_completion/`.
- Reachability graph actor + graph critic: Stage 3 seeds 0--2 plus documented post-hoc seeds 3--4 in the same completion artifact.
- Existing Distance/Reachability Top-k/Hungarian OOD results: `outputs/stage3/ood/` and `outputs/stage3/ood_summary.json`.

MAGAT/CASEC common-test evidence is a post-hoc baseline extension using the frozen common test, not a newly untouched sealed test. Graph-critic seeds 3--4 are also explicitly post-hoc.

## Exact missing cells

1. **Flat-M2-Curriculum-Matched**, five seeds. Existing `stage27_mappo_fixed_full_transfer_seed0..4` is not a substitute: its bridge phase is 150,000 transitions, uses `bridge_validation_seeds.json`, and its final phase uses `fixed_team_validation_seeds.json` with 30 validation episodes rather than the canonical Stage 3 protocol.
2. **Distance-Geometry-Only + M2**, five seeds. The existing Distance actor consumes common 14-D attacker node records containing derived penetration time, urgency, and reachability margin at indexes 7--9. The new encoder zeros only these inputs before node and edge construction while retaining geometry, confidence, age, group, validity, and distance top-k.
3. **Distance + GraphCritic under the canonical protocol**, five seeds. Existing `stage4_dac_*` runs use Stage 4 validation manifests, so they are unmatched and are not inserted into the canonical factorial.
4. **MAGAT and CASEC OOD evaluation**, five frozen checkpoints across the existing eight Stage 3 OOD configurations. No retraining is needed.

The matched factorial reuses Distance+M2 and Flat+GraphCritic. It becomes complete only after items 1 and 3 finish.

## Current confounds and claim boundaries

- Original flat/M2 controls do not share the Stage 3 curriculum and validation protocol; representation-only claims against them are controls, not strict ablations.
- Distance Relation's common attacker node contains derived threat-time values, so current results do not establish that raw geometry alone is sufficient.
- The strongest graph actor--graph critic result changes actor relation features and critic architecture, and two seeds were added post hoc. It does not isolate a critic main effect or actor--critic interaction.
- MAGAT and CASEC lack matched OOD coverage until evaluation-only item 4 is completed.
- Existing final seed dispersion supports a stability description, but it does not prove that learned relevance causes instability.
- Logical top-k pruning still executes on padded dense tensors; it is an information bottleneck, not measured sparse-compute acceleration.
- Population-shift evaluation is bounded to enumerated cases and is not unrestricted scalability.
- Collision exposure is measured, but no formal safety guarantee is implemented.

## Existing diagnostics and gaps

All three Distance/MAGAT/CASEC final runs log rollout interception, return, policy/value loss, entropy, approximate KL, clip fraction, actor and critic gradient norms, and learning rate. Validation interception is in `evaluation_metrics.csv`. MAGAT additionally logs attention entropy, maximum attention weight, candidate count, and relation-type attention mass. CASEC logs score mean/standard deviation, selected counts, auxiliary/proxy loss, and distance-selection overlap. Temporal selected-edge overlap between adjacent checkpoints was never logged and is unavailable.

The optional distance top-$k$ sensitivity study is not treated as completed evidence. No matched five-seed $k=1$, $k=4$, or unpruned checkpoints exist, and changing top-$k$ only at inference would not measure policies trained with those bottlenecks. New sensitivity training would expand the requested compute beyond the three necessary missing cells. Consequently, the paper specifies $k=2$ but does not claim that it is optimal.

## Work prepared by this branch

- Canonical protocol: `configs/kbs_canonical_protocol.yaml`.
- Missing-condition configs: `configs/kbs/`.
- Geometry-only encoder option: `relation_distance_geometry_only`.
- Guarded foreground training: `python -m scripts.kbs.train_condition`.
- Common-test evaluation: `python -m scripts.kbs.evaluate_common`.
- MAGAT/CASEC OOD evaluation: `python -m scripts.kbs.evaluate_learned_ood`.
- Reusable computation benchmark: `python -m scripts.kbs.benchmark_relations`.
- Partial-safe reporting: `python -m scripts.kbs.generate_artifacts`; missing cells are printed as pending and are never imputed from unmatched runs.

No full training or OOD evaluation was launched during this implementation pass.
