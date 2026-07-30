# Stage 4B Joint Fine-Tuning

The seed-0 development screen evaluated low-level learning-rate ratios 0.05,
0.10, and 0.25. Each uses a separate low-level optimizer, frozen compliant
reference, retention loss, and a bounded observed-guidance auxiliary loss.
The high-level target PPO optimizer remains separate.

All three variants were identical at reported evaluation precision:

| Metric | H0 | Joint variant |
|---|---:|---:|
| Development interception | 0.9778 | 0.9750 |
| Perfect-defense rate | 0.7333 | 0.8000 |
| Collision contact seconds | 1.3600 | 0.7333 |
| Boundary contact seconds | 1.0933 | 0.6400 |
| No-target frequency | 0.0000 | 0.3806 |
| Teacher agreement | 0.0000 | 0.5604 |
| Duplicate assignments | 0.0 | 286.5 |
| Urgent unassigned steps | 107.6 | 47.4 |
| Assignment compliance | 0.0000 | 0.6862 |

The predeclared middle ratio `0.10` is frozen before validation; it is not
selected as an interception improvement. The development result suggests a
possible safety trade-off, but that inference requires validation and cannot
override the failed upstream teacher and H3 mission gates.

On the untouched validation partition, the frozen 0.10 variant reaches 0.9433
interception versus 0.9683 for H0, perfect-defense 0.62 versus 0.72, and
collision contact 0.856 versus 0.680 seconds. Boundary contact improves from
1.124 to 0.864 seconds, but that isolated change does not offset the mission
and collision regressions. Its no-target frequency is 0.3811, teacher
agreement 0.5219, duplicate assignments 278.74, urgent-unassigned steps 57.62,
and assignment compliance 0.6821.

Gate decision: H4 fails. Seeds 1–4 and the Stage 4B sealed/OOD studies are not
opened.
