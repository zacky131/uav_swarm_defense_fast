# Stage 4B.2 Low-Level 1v1 Compliance

The three-seed validation gate passed after two diagnosed failures. The first
run exposed an incorrect single-defender reset at the lower arena margin. A
subsequent pure behavior-cloned controller exhibited closed-loop covariate
shift: seed 0 reached 1.00 interception, while seeds 1 and 2 reached 0.42 and
0.00 despite low teacher-action MSE.

The retained controller therefore uses local observed-track kinematic guidance
as an explicit target-conditioned prior and learns a bounded neural residual.
It consumes only the local structured observation and explicit target slot.
Hidden and packet-dropped target state is zero-masked and is never recovered
from centralized state.

| Training seed | Validation scenarios | Interception | Assigned captures | Wrong captures | Compliance | Distance reduction | Action alignment |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50 | 1.000 | 1.000 | 0.000 | 1.000 | 81.927 | 0.991 |
| 1 | 50 | 1.000 | 1.000 | 0.000 | 1.000 | 81.958 | 0.992 |
| 2 | 50 | 1.000 | 1.000 | 0.000 | 1.000 | 81.957 | 0.992 |

All training losses and gradient diagnostics were finite. Target switching
changes the deterministic action, no-target execution is finite, inactive
defenders and resolved targets are invalid, and noisy target features are
copied from the observed track.

Gate decision: pass. All three seeds exceed the required 95% validation
interception threshold. This is target-compliance evidence in the controlled
1v1 scenario, not yet evidence that a learned high-level allocator works.
