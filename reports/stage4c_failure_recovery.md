# Stage 4C Failure Recovery

Development-only tests injected failures at step 60. Global learned
reoptimization and conservative partial repair were compared over 30 paired
episodes.

| Failures | Method | Interception | Unaffected reassignment events | Failed targets recovered |
|---:|---|---:|---:|---:|
| 1 | Global | 0.7944 | 7.37 | 0.00 |
| 1 | Partial repair | 0.7944 | 7.37 | 0.00 |
| 2 | Global | 0.7028 | 4.90 | 0.00 |
| 2 | Partial repair | 0.7028 | 4.90 | 0.00 |

Partial repair preserved valid assignments in unit tests but produced no
closed-loop recovery advantage here. The failed primary targets were not
recovered by a surviving defender under the no-coalition, one-primary-target
constraint. Communication-loss and track-loss OOD evaluation was not opened
after Gate C failed.
