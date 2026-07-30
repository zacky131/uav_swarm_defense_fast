# Stage 4.3 Safety Intervention

Validation ranked and froze two interventions before the sealed 100-scenario safety partition was opened. Training seed is the replicate. These are engineering interventions and provide no formal safety guarantee.

## Validation-only screening

| Method | Intervention | Raw interception | Intervention interception | Raw collision contact (s) | Intervention contact (s) | Raw collision episodes | Intervention collision episodes | Raw boundary contact (s) | Intervention boundary contact (s) | Fallback | p95 latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| da | reward_low | 0.832 | 0.947 | 1.112 | 0.952 | 0.780 | 0.840 | 2.416 | 1.748 | 0.000 | 0.00 |
| da | cbf | 0.832 | 0.773 | 1.112 | 2.128 | 0.780 | 0.560 | 2.416 | 1.148 | 0.080 | 21.08 |
| da | mpc | 0.832 | 0.658 | 1.112 | 7.828 | 0.780 | 0.540 | 2.416 | 0.232 | 0.245 | 623.73 |
| dac | reward_low | 0.828 | 0.963 | 1.480 | 0.744 | 0.880 | 0.800 | 4.668 | 2.036 | 0.000 | 0.00 |
| dac | cbf | 0.828 | 0.778 | 1.480 | 0.324 | 0.880 | 0.580 | 4.668 | 1.532 | 0.050 | 2.72 |
| dac | mpc | 0.828 | 0.688 | 1.480 | 3.060 | 0.880 | 0.500 | 4.668 | 0.364 | 0.135 | 212.45 |

MPC was not retained: on D-A it increased collision contact from 1.112 s to 7.828 s, lost 20.8% relative interception, activated fallback on 24.5% of calls, and reached 624 ms p95 latency. D-AC + CBF had a strong seed-0 safety trade-off, but D-AC was rejected by the prior five-seed architecture freeze. The retained D-A pair is therefore reward-low plus CBF. Neither met every validation engineering target.

## Reward-penalty bridge sensitivity

| Policy | Interception | Collision contact (s) | Boundary contact (s) |
|---|---:|---:|---:|
| stage3_p1_relation_distance_phaseb_seed0__best_mission | 0.785 | 1.376 | 3.184 |
| stage4_da_penalty_high_bridge_seed0__best_mission | 0.775 | 0.336 | 0.696 |
| stage4_da_penalty_low_bridge_seed0__best_mission | 0.932 | 0.376 | 2.516 |
| stage4_da_penalty_medium_bridge_seed0__best_mission | 0.815 | 0.524 | 0.632 |
| stage4_dac_bridge_seed0__best_mission | 0.843 | 1.264 | 3.632 |
| stage4_dac_penalty_high_bridge_seed0__best_mission | 0.910 | 0.300 | 0.628 |
| stage4_dac_penalty_low_bridge_seed0__best_mission | 0.980 | 0.472 | 0.636 |
| stage4_dac_penalty_medium_bridge_seed0__best_mission | 0.917 | 0.504 | 0.736 |

## da + reward_low

| Seed | Raw interception | Intervention interception | Raw collision contact (s) | Intervention contact (s) | Raw boundary contact (s) | Intervention boundary contact (s) | Activation | Fallback | p95 latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.838 | 0.937 | 1.482 | 0.916 | 3.036 | 1.982 | 0.000 | 0.000 | 0.00 |
| 1 | 0.858 | 0.892 | 0.970 | 1.322 | 2.902 | 2.108 | 0.000 | 0.000 | 0.00 |
| 2 | 0.943 | 0.946 | 0.742 | 0.926 | 4.484 | 2.026 | 0.000 | 0.000 | 0.00 |
| 3 | 0.731 | 0.908 | 1.206 | 0.848 | 3.394 | 4.540 | 0.000 | 0.000 | 0.00 |
| 4 | 0.872 | 0.889 | 1.368 | 1.426 | 3.766 | 2.182 | 0.000 | 0.000 | 0.00 |

Collision-contact reduction: 5.7%; episodes-with-collision reduction: -0.2%; relative interception loss: -8.5%.

| Metric | Raw mean | Intervention mean |
|---|---:|---:|
| Unique collision events | 1.782 | 1.778 |
| Collision pair-steps | 5.768 | 5.438 |
| Minimum defender separation | 0.968 | 0.983 |
| Boundary entry events | 2.132 | 1.686 |
| Boundary violation steps | 17.582 | 12.838 |
| Total energy consumed | 0.271 | 0.266 |

Across-seed mean correction norm: 0.000; p95 correction norm: 0.000; infeasibility rate: 0.0%; fallback rate: 0.0%.

## da + cbf

| Seed | Raw interception | Intervention interception | Raw collision contact (s) | Intervention contact (s) | Raw boundary contact (s) | Intervention boundary contact (s) | Activation | Fallback | p95 latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.838 | 0.772 | 1.482 | 1.262 | 3.036 | 1.316 | 0.084 | 0.061 | 5.02 |
| 1 | 0.858 | 0.793 | 0.970 | 1.546 | 2.902 | 1.318 | 0.097 | 0.086 | 15.72 |
| 2 | 0.943 | 0.854 | 0.742 | 3.910 | 4.484 | 1.400 | 0.127 | 0.119 | 21.89 |
| 3 | 0.731 | 0.700 | 1.206 | 1.416 | 3.394 | 1.110 | 0.079 | 0.071 | 8.07 |
| 4 | 0.872 | 0.792 | 1.368 | 0.768 | 3.766 | 1.626 | 0.100 | 0.085 | 12.66 |

Collision-contact reduction: -54.3%; episodes-with-collision reduction: 29.4%; relative interception loss: 7.6%.

| Metric | Raw mean | Intervention mean |
|---|---:|---:|
| Unique collision events | 1.782 | 0.848 |
| Collision pair-steps | 5.768 | 8.902 |
| Minimum defender separation | 0.968 | 1.221 |
| Boundary entry events | 2.132 | 1.606 |
| Boundary violation steps | 17.582 | 6.770 |
| Total energy consumed | 0.271 | 0.260 |

Across-seed mean correction norm: 1.344; p95 correction norm: 2.150; infeasibility rate: 8.4%; fallback rate: 8.4%.

Reward-penalty sensitivity was evaluated with the unmodified mission reward. CBF and MPC report correction, infeasibility, fallback, and latency metrics. Neither retained intervention met the 50% collision contact and collision-episode targets on the sealed safety test. The results are partial engineering trade-offs, not a safety guarantee. Negative trade-offs are retained.
