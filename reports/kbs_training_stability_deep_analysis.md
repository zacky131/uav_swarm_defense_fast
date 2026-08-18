# Deep training-stability and selector analysis

All correlations are descriptive Spearman correlations across exactly n=5 training seeds; no causal interpretation is made.

- MAGAT-inspired PPO, `attention_entropy`: rho=-0.800, descriptive p=0.104, n=5.
- MAGAT-inspired PPO, `attention_mean_maximum_weight`: rho=0.800, descriptive p=0.104, n=5.
- CASEC-inspired sparse PPO, `casec_zeta_standard_deviation`: rho=0.400, descriptive p=0.505, n=5.
- CASEC-inspired sparse PPO, `pairwise_proxy_prediction_error`: rho=-0.900, descriptive p=0.037, n=5.
- CASEC-inspired sparse PPO, `casec_distance_selection_overlap`: rho=-0.500, descriptive p=0.391, n=5.

Validation interception is available in each run's `evaluation_metrics.csv`. Adjacent-checkpoint CASEC edge-mask overlap is unavailable because checkpoint-specific masks were not logged; the recorded distance-selection overlap is analyzed instead.
