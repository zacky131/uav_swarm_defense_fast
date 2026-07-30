# Stage 4B Target-Only PPO

The high-level target actor is initialized from behavior cloning and updated
at ten-step option boundaries. The target-conditioned low-level controller is
frozen. Rollouts store local observations, masks, previous assignment, age,
chosen target, old categorical log probability, local value, discounted
option reward, termination, truncation, duration, active mask, and
teacher/policy provenance. Teacher-provenance actions are excluded from the
on-policy actor loss.

Seed 0 completed four finite updates. Teacher mixing annealed from 0.50 to
zero. The last collection reported:

| Diagnostic | Value |
|---|---:|
| Categorical entropy | 0.6112 |
| Approximate target KL | 0.000554 |
| Clip fraction | 0.00684 |
| Value loss | 0.3932 |
| Explained variance | 0.2386 |
| No-target frequency | 0.2266 |
| Invalid assignments | 0 |
| Duplicate assignments per option | 1.625 |
| Urgent unassigned per option | 0.1875 |
| Switch rate | 0.3945 |
| Teacher provenance | 0.000 |

On 50 untouched validation scenarios, H3 seed 0 reaches 0.955 interception
versus 0.968 for H0. Perfect defense is 0.66 versus 0.72; collision contact is
0.836 versus 0.680 seconds; boundary contact is 1.020 versus 1.124 seconds.
The allocator remains non-collapsed (no-target 0.314), respects all masks,
reaches 0.569 teacher agreement and 0.685 assignment compliance, but produces
321.36 duplicate assignments per episode.

Gate decision: numerical stability and anti-collapse controls pass for the
verified seed, but the scientific performance gate does not. Additional
training seeds are retained only to measure stability, not to select a
positive result. The Stage 4B sealed and OOD partitions remain unopened.
