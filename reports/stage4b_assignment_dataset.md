# Stage 4B Assignment Demonstration Dataset

The dataset was generated once from the frozen observable Hungarian teacher,
the seed-0 target-conditioned low-level checkpoint, and the 30-episode
Stage 4B development partition. No validation, sealed, or OOD seeds were
accessed.

| Field | Value |
|---|---:|
| Schema | `stage4b-assignment-v1` |
| Generation commit | `3eb3b5e9d38841b8a38395cb9ab4867fbbe0d699` |
| Episodes | 30 |
| High-level decisions | 2,432 |
| Observation width | 372 |
| Target-mask width | 21 |
| No-target labels | 232 |
| No-target frequency | 0.095395 |
| Dataset content SHA-256 | `a0996d857c4774975a9fabd2ab4cba6abd5ee09f689c4456415ed0f2a43bbfb8` |
| Compressed NPZ SHA-256 | `a86f7dd050920ae84a352e0c4b572cb22033d5d5e3885a18ba34f846312f0452` |

The actor columns are limited to the local structured observation, valid
target mask, previous assignment, and normalized assignment age. Teacher
costs are stored as supervision/audit data and are not passed to the actor.
The manifest records environment, teacher-config, and seed-file hashes.

The deterministic schema round-trip and content-digest tests pass. Episode
seeds, rather than individual rows, are split between BC training and
validation to prevent trajectory leakage.
