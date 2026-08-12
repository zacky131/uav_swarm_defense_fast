# Strict-local k=1 protocol freeze

- Branch: `kbs-final-two-issues`
- Source commit at freeze: `3761e0b12c0abfb4cd262512fc53bc82a45d8925`
- Intended experimental change: `observation.strict_local_actor=true` only.
- Actor/critic: distance-relation k=1 actor and M2 centralized team-value critic.
- Budgets: 200,000 bridge transitions + 500,000 final transitions.
- Seeds: 0--4; validation and constrained checkpoint selection are unchanged.
- The critic remains centralized during training; only actor execution information changes.
- Full training may begin only while every digest below still matches.

| frozen file | SHA-256 |
|---|---|
| `configs/kbs/topk_k1.yaml` | `d63345aa14d40c2595224070bd9d2f71c664ddd38d6f470bbae04f87505d42a2` |
| `configs/kbs_strict_local_k1.yaml` | `5c72bfe35c6f8c6b5bb18a73d3c4d0ed841a6ca8bc32f882c3b592ec3a2db976` |
| `configs/stage2/fixed_layout_mixed_curriculum.yaml` | `38bedbded5cce1f3b0cebd092d035d3dfc51239b3ebb21707977b904bd8c641d` |
| `configs/kbs/strict_local_bridge.yaml` | `74067f8aa0c1763d51af6d534f836be12994204bb651b5fd0d86ba10c16f571f` |
| `configs/stage2/fixed_team_multi_wave.yaml` | `a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16` |
| `configs/kbs/strict_local_final.yaml` | `b0752bbf0efe69d8c3b18fe36aa2e74693c9d44fb8eb7531078cbd85c2634341` |
| `configs/evaluation/stage3_validation_seeds.json` | `6d77e7c2398fd04d6e9fb596433651352ac8bd6926ca3594c4c8bedccea68b91` |
| `configs/evaluation/stage3_sealed_test_seeds.json` | `5140f107c7edb513b36fdfbcc258319da8ea83dde6f1d77a877ea788fa186a0f` |
| `configs/evaluation/kbs_confirmatory_test_seeds.json` | `2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0` |
| `configs/evaluation/stage3_ood_test_seeds.json` | `d5109ad984749ffec8706aee14ad702460b35e78ab0b83fdf2d6050bb36c0255` |
