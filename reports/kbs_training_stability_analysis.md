# KBS training-stability analysis

This report reuses existing five-seed logs; no retraining was launched.

## Distance Relation

Available logged diagnostics: policy_loss, value_loss, entropy, approx_kl, clip_fraction, actor_gradient_norm, critic_gradient_norm, learning_rate, rollout_return, interception_rate.

Unavailable requested diagnostics: none.

Validation interception is available in evaluation_metrics.csv and is plotted separately from rollout interception.

| Diagnostic | Early mean | Late mean | Late seed range |
|---|---:|---:|---:|
| training interception | 0.3926 | 0.7504 | [0.6049, 0.8528] |
| validation interception | 0.5157 | 0.8587 | [0.7783, 0.95] |
| episode return | -5.692 | 5.212 | [1.462, 7.286] |
| policy entropy | 0.9782 | 0.6991 | [0.5985, 0.7906] |
| approximate KL | 0.00526 | 0.002106 | [0.001909, 0.002215] |
| actor loss | -0.004596 | -0.003723 | [-0.003898, -0.003365] |
| critic/value loss | 0.1645 | 0.1361 | [0.1265, 0.1472] |
| actor gradient norm | 0.5094 | 0.8305 | [0.8046, 0.8826] |
| critic gradient norm | 0.3016 | 0.2403 | [0.2333, 0.2537] |
| clip fraction | 0.06147 | 0.01816 | [0.01567, 0.01968] |
| learning rate | 0.0002859 | 3e-05 | [3e-05, 3e-05] |

## MAGAT-inspired PPO

Available logged diagnostics: policy_loss, value_loss, entropy, approx_kl, clip_fraction, actor_gradient_norm, critic_gradient_norm, learning_rate, rollout_return, interception_rate, attention_entropy, attention_mean_maximum_weight, attention_mass_teammate, attention_mass_attacker, attention_mass_asset.

Unavailable requested diagnostics: none.

Validation interception is available in evaluation_metrics.csv and is plotted separately from rollout interception.

| Diagnostic | Early mean | Late mean | Late seed range |
|---|---:|---:|---:|
| training interception | 0.11 | 0.5692 | [0.1043, 0.8834] |
| validation interception | 0.1213 | 0.64 | [0.065, 0.95] |
| episode return | -10.63 | 0.8025 | [-9.966, 10.43] |
| policy entropy | 1.249 | 0.8978 | [0.677, 1.22] |
| approximate KL | 0.003334 | 0.00141 | [0.001135, 0.001635] |
| actor loss | -0.001829 | -0.001753 | [-0.002079, -0.001062] |
| critic/value loss | 0.06868 | 0.1374 | [0.05868, 0.1936] |
| actor gradient norm | 0.3497 | 0.5889 | [0.4738, 0.696] |
| critic gradient norm | 0.238 | 0.2555 | [0.1786, 0.3468] |
| clip fraction | 0.0311 | 0.009874 | [0.006268, 0.01164] |
| learning rate | 0.0002859 | 3e-05 | [3e-05, 3e-05] |
| attention entropy | 1.701 | 1.479 | [1.252, 1.574] |
| attention mean maximum weight | 0.2404 | 0.3483 | [0.2974, 0.4676] |
| attention mass teammate | 0.4532 | 0.4433 | [0.2863, 0.5001] |
| attention mass attacker | 0.366 | 0.3622 | [0.303, 0.4696] |
| attention mass asset | 0.1808 | 0.1945 | [0.1567, 0.2441] |

## CASEC-inspired sparse PPO

Available logged diagnostics: policy_loss, value_loss, entropy, approx_kl, clip_fraction, actor_gradient_norm, critic_gradient_norm, learning_rate, rollout_return, interception_rate, casec_zeta_mean, casec_zeta_standard_deviation, auxiliary_loss, pairwise_proxy_prediction_error, casec_distance_selection_overlap.

Unavailable requested diagnostics: adjacent-checkpoint selected-edge overlap.

Validation interception is available in evaluation_metrics.csv and is plotted separately from rollout interception.

| Diagnostic | Early mean | Late mean | Late seed range |
|---|---:|---:|---:|
| training interception | 0.1757 | 0.3108 | [0.1031, 0.6345] |
| validation interception | 0.192 | 0.373 | [0.08, 0.79] |
| episode return | -10.05 | -5.658 | [-10.12, 1.425] |
| policy entropy | 1.23 | 1.071 | [0.8972, 1.222] |
| approximate KL | 0.006359 | 0.004111 | [0.001149, 0.007913] |
| actor loss | -0.001724 | -0.001371 | [-0.001892, -0.000367] |
| critic/value loss | 0.09785 | 0.1258 | [0.0556, 0.2131] |
| actor gradient norm | 0.3656 | 0.5593 | [0.4479, 0.7096] |
| critic gradient norm | 0.2816 | 0.2207 | [0.1398, 0.312] |
| clip fraction | 0.05746 | 0.01558 | [0.006498, 0.02412] |
| learning rate | 0.0002859 | 3e-05 | [3e-05, 3e-05] |
| casec zeta mean | 0.006275 | 0.003899 | [0.001389, 0.009542] |
| casec zeta standard deviation | 0.006361 | 0.00504 | [0.0009217, 0.01402] |
| auxiliary loss | 0.911 | 0.9518 | [0.9167, 0.9799] |
| pairwise proxy prediction error | 0.911 | 0.9518 | [0.9167, 0.9799] |
| casec distance selection overlap | 0.7385 | 0.786 | [0.7013, 0.865] |

## Interpretation

Distance selection fixes relation relevance before PPO optimization. MAGAT-inspired attention and CASEC-inspired sparsification jointly learn relevance and control. The observed seed variability is consistent with, but does not causally establish, this additional optimization burden. CASEC adjacent-checkpoint selected-edge overlap is unavailable because checkpoint-specific relation masks were not logged; the logged overlap is against distance selection, not temporal overlap.
