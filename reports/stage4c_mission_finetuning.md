# Stage 4C Mission Fine-Tuning

F1 froze the low-level actor and updated only the pairwise score network for 60
development episodes per seed. It used feasible Gumbel-perturbed hard
projections, a clipped score-function mission estimator, annealed Sinkhorn
diagnostics, entropy, and Hungarian teacher retention.

Across five validation replicates:

| Method | Interception | Return | Collision fraction | Boundary fraction | Energy |
|---|---:|---:|---:|---:|---:|
| Hungarian teacher | 0.85000 | 6.6835 | 0.003573 | 0.010196 | **0.22446** |
| M4 fine-tuned | 0.84833 | 6.6586 | 0.003513 | 0.010045 | 0.22576 |

Mission fine-tuning did not improve imitation or Hungarian robustly. The paired
interception difference is -0.00167 (95% bootstrap CI -0.00467 to +0.00133).
Return and safety intervals cross zero, and energy is worse. Consequently
**Gate C fails** under the requirement for a meaningful, stable improvement.
F2/F3 joint actor tuning is not justified.
