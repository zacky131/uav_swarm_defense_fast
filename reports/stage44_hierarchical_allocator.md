# Stage 4.4 Hierarchical Tactical Allocator

This is a one-training-seed development result. No confirmation, safety, or OOD test partition was opened for hierarchy selection. The actor consumes only local structured observations and explicit visibility masks; the centralized graph state is restricted to the training critic.

High-level parameters: 41542 actor and 68545 critic. The factorized target/role policy acts every 10 low-level steps.

| Method | Interception | Duplicate assignments | Target changes | Role changes | Unassigned urgent steps | Idle time | Support duration | Collision contact (s) | Boundary contact (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| h0 | 0.953 | 0.0 | 0.0 | 0.0 | 173.7 | 165.7 | 0.0 | 0.773 | 1.880 |
| hungarian | 0.706 | 0.0 | 20.9 | 0.0 | 20.3 | 79.6 | 0.0 | 1.387 | 5.513 |
| learned | 0.953 | 0.0 | 0.0 | 16.0 | 173.7 | 165.7 | 139.8 | 0.773 | 1.880 |
| learned_cbf | 0.925 | 0.0 | 0.0 | 16.8 | 186.1 | 168.6 | 143.3 | 0.167 | 1.053 |
| switching | 0.714 | 0.0 | 17.6 | 0.0 | 21.1 | 78.9 | 0.0 | 0.827 | 4.640 |

## Decision

The learned allocator is not retained. It converged deterministically to the explicit no-target action, so its motion and interception match H0. It did learn nontrivial role changes, but those roles had no target-conditioned effect. CBF reduced collision contact for this degenerate policy while slightly reducing interception.

Hungarian and switching-aware Hungarian expose nontrivial target decisions and eliminate duplicates, validating the assignment metrics, but both reduce interception substantially because target-guidance residuals interfere with the strong learned motion controller. The switching-aware baseline is the stronger classical allocator but still does not beat H0.

The selected controller therefore remains H0: the reward-low distance graph motion policy. This is a negative hierarchy result, not evidence that explicit allocation is generally ineffective. Likely limitations are short high-level training, fixed guidance blending, and target conditioning that was not jointly pretrained with the motion actor.
