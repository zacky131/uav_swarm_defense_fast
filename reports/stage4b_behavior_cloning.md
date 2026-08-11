# Stage 4B Target Behavior Cloning

Three target-only pointer actors were trained from the frozen demonstration
dataset. The no-target logit began at `-2.0`; inverse-frequency class
balancing and an entropy coefficient of `0.001` were used. The held-out split
contains complete episodes and is identical across training seeds.

| Training seed | Top-1 agreement | Top-3 agreement | Cross-entropy | Entropy | Valid action | Predicted no-target | No-target precision | No-target recall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.8631 | 0.9901 | 0.3242 | 0.3637 | 1.000 | 0.1032 | 1.000 | 1.000 |
| 1 | 0.8651 | 0.9881 | 0.3223 | 0.3644 | 1.000 | 0.1032 | 1.000 | 1.000 |
| 2 | 0.8671 | 0.9881 | 0.3215 | 0.3671 | 1.000 | 0.1032 | 1.000 | 1.000 |

The imitation gate passes: the action distribution is nontrivial, no-target
does not collapse, all selected actions obey the local mask, and deterministic
checkpoint reload is exact.

End-to-end seed-0 validation with the frozen target-conditioned controller is
scientifically negative. H2 reaches 0.948 interception versus 0.968 for H0,
perfect-defense 0.60 versus 0.72, and collision contact 0.828 versus 0.680
seconds. It reduces boundary contact (0.996 versus 1.124 seconds) and urgent
unassigned steps (44.54 versus 119.62), but produces 303.72 duplicate
assignments per episode. Deterministic evaluation has 0.346 no-target
frequency, 1.000 valid-target rate, 0.561 teacher agreement, and 0.683
assignment compliance.

Therefore behavior cloning solves the categorical collapse symptom but does
not recover mission performance.
