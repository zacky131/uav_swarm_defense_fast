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
verified seed, but the scientific performance gate does not.

Seeds 1 and 2 were then run only to measure required development stability:

| Training seed | Paired H0 interception | H3 interception | H3 collision contact | No-target frequency | Valid action | Duplicate assignments | Compliance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.9683 | 0.9550 | 0.836 | 0.3139 | 1.000 | 321.36 | 0.685 |
| 1 | 0.9133 | 0.9017 | 0.544 | 0.2752 | 1.000 | 363.10 | 0.707 |
| 2 | 0.9650 | 0.9683 | 0.700 | 0.3992 | 1.000 | 273.98 | 0.717 |

All three optimization runs remain finite and anneal teacher provenance to
zero, but two of three lose paired interception and seed 1 is weak in absolute
mission performance. Mean H3 interception is 0.9417 versus paired H0 0.9489.
The mean paired effect is -0.00722.

The seed-0 no-coordination-shaping ablation reaches 0.9611 interception,
0.780 seconds collision contact, and 0.880 seconds boundary contact on the
development partition. It does not provide a validation-based reason to
discard the frozen shaping configuration.

Final H3 decision: fail the scientific performance gate. The Stage 4B sealed
and OOD partitions remain unopened.
