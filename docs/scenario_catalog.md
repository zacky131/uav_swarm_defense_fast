# Scenario Catalog

- `easy_debug`: two active defenders, three fixed direct attackers, no noise.
- `multi_wave`: six available defenders, twenty mixed-strategy attackers.
- `saturation`: eight defenders, forty high-rate reactive/approximate attackers.
- `coordinated_split`: reserve activation and separated scripted sectors.
- `noisy_partial_observation`: missed detections, noise, delay, and packet loss.
- `zero_shot_large`: twelve defenders and sixty coordinated attackers.

Each file recursively overrides `default.yaml` and may change maximum
dimensions; spaces are therefore created only after the resolved config loads.

Stage 3 adds a frozen OOD suite under `configs/stage3/`:

- populations `3/8`, `5/16`, `6/24`, and `8/40`
  (defenders/attacker capacity);
- unseen defender/attacker speed ratio, capture radius, and wave timing;
- coordinated-split plus Apollonius-approximation waves;
- sector-concentrated attacks;
- staggered decoys with position/velocity noise, missed detections,
  communication delay, and packet loss.

These scenarios use only `stage3_ood_test_seeds.json`. They are evaluated after
the Stage 3 architecture freeze and never used for checkpoint selection.
