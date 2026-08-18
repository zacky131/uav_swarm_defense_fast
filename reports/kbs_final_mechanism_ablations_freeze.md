# Final KBS mechanism-ablation protocol freeze

- Branch: `kbs-final-mechanism-ablations`
- Git commit before implementation commit: `02c8e1b65c7833fd2b7507ffbd29d1cc422e29a8`
- Worktree dirty at freeze: `true`
- Training seeds: 0, 1, 2, 3, 4
- Diagnostic smoke seed: 9911
- Long jobs launched by this freeze: no

## Frozen mechanisms

Random-k1 selects exactly one uniformly pseudo-random valid teammate and one uniformly pseudo-random valid visible attacker independently. The deterministic rank key is the frozen training seed, semantic stream, quantized ego/candidate observation, and stable entity slot. It consumes no global RNG state.

Untyped/shared-message k1 retains canonical nearest-per-type selection and shares one edge encoder and one message MLP between DD and AD. It adds no type token; node encoders, masked aggregation, context path, residual update, and action head remain unchanged.

## Actor parameter counts

- Canonical k1: 70,164
- Random-k1: 70,164
- Untyped/shared-message k1: 55,156

The shared condition has lower capacity as an unavoidable consequence of weight sharing; inference is restricted to typed versus shared processing under these implemented architectures.

## Frozen files

| Path | SHA-256 |
|---|---|
| `configs/kbs/topk_k1.yaml` | `d63345aa14d40c2595224070bd9d2f71c664ddd38d6f470bbae04f87505d42a2` |
| `configs/kbs_random_k1.yaml` | `9a9bb533c13ad5b7a6ab64ab6d1a356bb4ee519f476ed44c53a394589acaafc0` |
| `configs/kbs_untyped_k1.yaml` | `e131a4ea7f1ad258bb8fb598f60c0e0d08316699208de1fdf527fd164c544437` |
| `configs/stage2/fixed_layout_mixed_curriculum.yaml` | `38bedbded5cce1f3b0cebd092d035d3dfc51239b3ebb21707977b904bd8c641d` |
| `configs/stage2/fixed_team_multi_wave.yaml` | `a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16` |
| `configs/evaluation/stage3_validation_seeds.json` | `6d77e7c2398fd04d6e9fb596433651352ac8bd6926ca3594c4c8bedccea68b91` |
| `configs/evaluation/stage3_sealed_test_seeds.json` | `5140f107c7edb513b36fdfbcc258319da8ea83dde6f1d77a877ea788fa186a0f` |
| `configs/evaluation/kbs_confirmatory_test_seeds.json` | `2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0` |
| `scripts/kbs/final_mechanism_ablations_common.py` | `7a871a299b2df36edcaf85f0b844e8f873aa10ce2dd322498b0cadfcc872ac58` |
| `scripts/kbs/train_final_mechanism_ablation.py` | `8ed831a6353dee63457bbebb9756c811a137711797562d4de929de3178c76758` |
| `scripts/kbs/evaluate_final_mechanism_ablation.py` | `a6f5ac58ccc86739b7839beb0359bfde6dd066990d4eddf2dc43d03ad874b530` |
| `src/uav_swarm_defense/learning/config.py` | `1ede80e2fe97a18628d28dc4c71a288f0b95123b2f8abec3fd3eeace1bd1ef5e` |
| `src/uav_swarm_defense/cli/train.py` | `a0b8b815e4f9d8b773854b9b35449a14354bf71a00ece664af3e123ff64d84b6` |
| `src/uav_swarm_defense/graph_learning/checkpoint_schema.py` | `5707954759670f914973032063e258f83b53ff06d864d720016fc70577f643ab` |
| `src/uav_swarm_defense/graph_learning/local_edges.py` | `f30669f932f938ae8a8603de10571003f74389d73349c645378cae29d1153611` |
| `src/uav_swarm_defense/networks/actor_factory.py` | `c404d1c2e1b49606d24478518f9475e06701d9f1f681e9c4337d47c88bf96ae1` |
| `src/uav_swarm_defense/networks/graph_blocks.py` | `d3b87b28350294f1cac3cabf9d43861106cc86333f85447826afe4eb1f960a9a` |
| `src/uav_swarm_defense/networks/relation_actor.py` | `a5fd79c699f92e80f2560849243aed7fb4854a82165ee34fdc008eed40216a49` |

## Evaluation language

The 400-scenario result is a frozen-checkpoint evaluation on the precommitted bank. It is not a new researcher-blind confirmation. No method definition may change after full training or evaluation starts.
