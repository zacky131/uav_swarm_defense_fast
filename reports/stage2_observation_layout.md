# Stage 2 Observation Layout

The motion actor always receives a `float32` vector concatenated in this fixed
order:

1. `ego`
2. flattened `defenders`
3. `defender_mask`
4. flattened `attackers`
5. `attacker_mask`
6. `base_summary`

`target_action_mask` is intentionally excluded because Stage 2 has no learned
target-selection action. Entity visibility and validity masks remain explicit
features.

| Configuration | Ego | Defender entities | Defender mask | Attacker entities | Attacker mask | Summary | Actor input | State | MAPPO critic input |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `easy_motion.yaml` | 14 | 2 × 12 = 24 | 2 | 4 × 14 = 56 | 4 | 6 | 106 | 68 | 82 |
| `intermediate_curriculum.yaml` | 14 | 3 × 12 = 36 | 3 | 6 × 14 = 84 | 6 | 6 | 149 | 98 | 112 |
| `fixed_layout_curriculum.yaml` | 14 | 4 × 12 = 48 | 4 | 20 × 14 = 280 | 20 | 6 | 372 | 248 | 262 |
| `fixed_team_multi_wave.yaml` | 14 | 4 × 12 = 48 | 4 | 20 × 14 = 280 | 20 | 6 | 372 | 248 | 262 |
| `partial_observation.yaml` | 14 | 4 × 12 = 48 | 4 | 20 × 14 = 280 | 20 | 6 | 372 | 248 | 262 |
| `saturation_eval.yaml` | 14 | 8 × 12 = 96 | 8 | 40 × 14 = 560 | 40 | 6 | 724 | 488 | 502 |

The MAPPO critic input is `centralized_state + local_ego_features`, replicated
per defender. The actor never receives centralized state.

The fixed-layout curriculum deliberately has the same complete observation and
centralized-state layout as the fixed-team scenario, so its checkpoints can be
used for a later curriculum transfer after structural compatibility checks.
