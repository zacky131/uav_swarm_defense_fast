# Reachability-k1 protocol freeze

- Branch: `kbs-final-reachability-and-validation`
- Commit before freeze commit: `8b1a2a4ced2c1b8cd2a4890928d23f8938db96cd`
- Generated UTC: `2026-08-21T10:43:17Z`
- Training seeds: 0, 1, 2, 3, 4
- Smoke seed: 9911 (excluded from paper)
- Bridge/final transitions: 200,000 / 500,000
- Only intended difference from historical Reachability top-2: `graph_top_k: 2 -> 1`

## Frozen files

| Path | SHA-256 |
|---|---|
| `configs/kbs/reachability_k1.yaml` | `10cab19bfa251b94231f5e9d7f2af023f8e4bdddcc9c10450f62aacaf6e116fc` |
| `configs/learning/stage3_reachability_topk.yaml` | `340ebad9308e89af5b50c8c7ccf7a2138897aec74605e26366bcfe54543dca35` |
| `configs/stage2/fixed_layout_mixed_curriculum.yaml` | `38bedbded5cce1f3b0cebd092d035d3dfc51239b3ebb21707977b904bd8c641d` |
| `configs/stage2/fixed_team_multi_wave.yaml` | `a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16` |
| `configs/evaluation/stage3_validation_seeds.json` | `6d77e7c2398fd04d6e9fb596433651352ac8bd6926ca3594c4c8bedccea68b91` |
| `configs/evaluation/stage3_sealed_test_seeds.json` | `5140f107c7edb513b36fdfbcc258319da8ea83dde6f1d77a877ea788fa186a0f` |
| `configs/evaluation/kbs_confirmatory_test_seeds.json` | `2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0` |
| `scripts/kbs/final_completion_common.py` | `08a4bf719e7d995e20242449b20597233e7bdeaf6c9fa02d1cdbb86c6bb7965f` |
| `scripts/kbs/train_reachability_k1.py` | `a6c718cada89bc4320e0df5c25bb472a0b9f6abe38ba0b8cc51d71df46e4e1af` |
| `scripts/kbs/freeze_reachability_k1.py` | `b3d557d65663040609223db74ec726cfdbf0847c159ef27bce350e18cc88b561` |
| `scripts/kbs/evaluate_reachability_k1.py` | `e491262a9b1c531be0219f78ec523f8c673b24e23e216fc53361fb69f3f21bc1` |
| `src/uav_swarm_defense/graph_learning/local_edges.py` | `f30669f932f938ae8a8603de10571003f74389d73349c645378cae29d1153611` |
| `src/uav_swarm_defense/graph_learning/pruning.py` | `b2eb4416e4917ccd44aecc6b0ac705539a58c369f8e3c3497205641997c5a948` |
| `src/uav_swarm_defense/networks/relation_actor.py` | `a5fd79c699f92e80f2560849243aed7fb4854a82165ee34fdc008eed40216a49` |
| `src/uav_swarm_defense/networks/actor_factory.py` | `c404d1c2e1b49606d24478518f9475e06701d9f1f681e9c4337d47c88bf96ae1` |
| `src/uav_swarm_defense/learning/trainer.py` | `4bd91a43eba7be6ceacd74c479a15e6805ed26e70c7b7810d27ed7669bf1c97d` |
