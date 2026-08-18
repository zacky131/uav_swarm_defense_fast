# Final KBS mechanism ablations: repository audit

- Branch: `kbs-final-mechanism-ablations`
- Source commit: `02c8e1b65c7833fd2b7507ffbd29d1cc422e29a8`
- Audit date: 2026-08-18
- Long training or evaluation launched during audit: no

## Canonical reference

- Learning configuration: `configs/kbs/topk_k1.yaml`
- Configuration SHA-256: `d63345aa14d40c2595224070bd9d2f71c664ddd38d6f470bbae04f87505d42a2`
- Actor: `relation_distance`, independently selected nearest teammate and nearest visible attacker (`graph_top_k: 1`)
- Critic: centralized `m2_team_value`
- Actor parameters: 70,164 for every canonical seed
- Bridge environment: `configs/stage2/fixed_layout_mixed_curriculum.yaml` (`38bedbded5cce1f3b0cebd092d035d3dfc51239b3ebb21707977b904bd8c641d`)
- Final environment: `configs/stage2/fixed_team_multi_wave.yaml` (`a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16`)

| Training seed | Selected checkpoint | Step | SHA-256 |
|---:|---|---:|---|
| 0 | `runs/kbs_topk_k1_final_seed0/checkpoints/best_mission.pt` | 500000 | `9b09549b3b51dd1a1a37a9dd2f761c6739e10995fefa76dca553eeb593663da1` |
| 1 | `runs/kbs_topk_k1_final_seed1/checkpoints/best_mission.pt` | 500000 | `e33f309d516f9a86cb38946abe061386243634affbebf690778be0f0efb0ed62` |
| 2 | `runs/kbs_topk_k1_final_seed2/checkpoints/best_mission.pt` | 500000 | `93339de7c47d1438cb9dd01d5f58471a775195ea6ce54b342f20c2ef881254d8` |
| 3 | `runs/kbs_topk_k1_final_seed3/checkpoints/best_mission.pt` | 500000 | `314348984e68d022fcfe99100cdd4da97c22c214c19d08596673c83ec530050d` |
| 4 | `runs/kbs_topk_k1_final_seed4/checkpoints/best_mission.pt` | 200704 | `0af32282de3d044afbc5b919c0acf87891d8bf75c1f0127253a0a944064c2d8d` |

These are validation-selected checkpoints; the selected step need not be the last training step.

## Actor mechanism

- `src/uav_swarm_defense/networks/relation_actor.py` parses the stable structured observation, encodes ego, teammate, attacker, and asset/context entities, and applies two relation-update blocks.
- `src/uav_swarm_defense/graph_learning/local_edges.py` constructs DD and AD edge features. For canonical distance selection it applies `deterministic_topk_mask` independently to valid teammate and visible-attacker masks using negative normalized distance.
- `src/uav_swarm_defense/networks/graph_blocks.py` contains separate `dd_edge_encoder`/`da_edge_encoder` and `dd_message`/`da_message` modules. It aggregates each semantic type independently with the finite masked mean from `entity_encoders.py`.
- The asset/context message uses its own `asset_message` path and is always included in the residual update.
- The actor never consumes the M2 centralized critic state during execution. The M2 critic is constructed in `algorithms/mappo.py` and is training-only under CTDE.

## Training and checkpoint selection

- Training seeds: 0, 1, 2, 3, 4.
- Curriculum: 200,000 bridge transitions followed by 500,000 fixed-team transitions.
- Rollout: 8 vector environments, 256 steps, 8 minibatches, 5 PPO epochs.
- PPO: discount 0.99, GAE 0.95, clip 0.20, entropy coefficient 0.01, value coefficient 0.50, gradient norm 0.50.
- Optimizer: actor and critic Adam learning rates 0.0003, linearly annealed to 0.00003; epsilon 1e-5.
- Validation: every 50,000 transitions on 50 seeds from `configs/evaluation/stage3_validation_seeds.json` (`6d77e7c2398fd04d6e9fb596433651352ac8bd6926ca3594c4c8bedccea68b91`).
- Feasibility: collision-contact fraction at most 0.02 and boundary-contact fraction at most 0.05.
- Ranking: feasibility, interception rate, unique collision events, boundary-entry events, then earlier global step. `best_mission.pt` is the frozen selected checkpoint.
- Run safety is enforced by `scripts/kbs/common.py::complete_run`: complete runs are verified/skipped and incomplete run directories are refused.

## Evaluation manifests and result format

- Common 100-scenario manifest: `configs/evaluation/stage3_sealed_test_seeds.json`; SHA-256 `5140f107c7edb513b36fdfbcc258319da8ea83dde6f1d77a877ea788fa186a0f`; seeds 6200--6299.
- Precommitted 400-scenario bank: `configs/evaluation/kbs_confirmatory_test_seeds.json`; SHA-256 `2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0`; seeds 910000--910399.
- The bank has already been accessed by earlier work. New results must be called frozen-checkpoint evaluation on the precommitted 400-scenario bank, not newly researcher-blind confirmation.
- `evaluation/checkpoint_evaluator.py` writes one `episode_metrics.csv` row per immutable scenario seed and one `aggregate_metrics.json` per policy.
- Existing paired/statistical helpers use training seed as the inferential replicate and support 10,000-resample bootstrap summaries.

## Qualitative evidence reuse

- Frozen seed-0 checkpoints exist for canonical k=1, original k=2, and all-valid. Their SHA-256 values are respectively `9b09549b...63da1`, `2ba37a57...a94e`, and `403e7678...f6e6`.
- The environment exposes defender/attacker state arrays, active/intercepted/penetrated masks, episode seed, simulation step, sensing masks, and event-state transitions. No policy behavior change is required for trajectory logging.
- Selected local masks can be reconstructed from the exact actor observation and frozen selector at each step. The figure must use seed 0 for every checkpoint, the scalar-outcome representativeness rule, and 25/50/75 percent of resolved episode time before traces are plotted.

## Manuscript and artifact pipeline

- Primary manuscript for this protocol: `paper/manuscript_rev1.tex`.
- Table 7 placeholder is `tab:missing-ablations` in the subsection “Required follow-up evidence”. Its random-k1 and untyped/shared-message rows are pending.
- The same subsection contains the qualitative trajectory/edge placeholder immediately after Table 7.
- Existing paper artifacts are generated under `paper/tables`, `paper/figures`, and `paper/generated`; strict validation is run by `scripts/paper/build_all_paper_artifacts.py`.

## Required new code and unchanged reuse

New code is limited to: a reproducible uniform-valid per-type selector; a shared DD/AD edge/message block; two matched configs; freeze/checkpoint/evaluation/statistics guards; objective trajectory logging and plotting; focused tests; and a foreground-only README.

Unchanged components are: entity and context encoders, edge contents, masked means, residual update, action head/distribution, M2 critic, PPO, reward, environments, curricula, budgets, validation manifest/schedule, feasibility thresholds, checkpoint ranking, common/bank manifests, canonical checkpoints/results, and all earlier KBS artifacts.
