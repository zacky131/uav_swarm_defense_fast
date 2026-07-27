# Observation and Action Specification

All continuous observation arrays are finite `float32` values clipped to
`[-1, 1]`; masks are `int8`/`MultiBinary`.

| Observation key | Shape | Meaning |
|---|---:|---|
| `ego` | `[14]` | normalized pose, velocity, heading, speed, energy, active flag, line distance, time, active fraction, assignment, role |
| `defenders` | `[D,12]` | relative pose/velocity, distance/bearing, active, energy, link, assignment agreement, collision risk |
| `defender_mask` | `[D]` | sensed or communicated peers; ego excluded |
| `attackers` | `[A,14]` | noisy relative track, distance/bearing, penetration time, urgency, reachability, confidence, age, group, active |
| `attacker_mask` | `[A]` | physically detected stable slots |
| `target_action_mask` | `[A+1]` | active slots plus always-valid no-target |
| `base_summary` | `[6]` | aggregate active/spawned/resolved threat and time summary |

Motion actions contain normalized acceleration and angular rate. Hybrid actions
add `deployment: Discrete(3)` and `target: Discrete(A+1)`. Spaces are fixed at
construction and never change during an episode.

