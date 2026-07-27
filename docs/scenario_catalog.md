# Scenario Catalog

- `easy_debug`: two active defenders, three fixed direct attackers, no noise.
- `multi_wave`: six available defenders, twenty mixed-strategy attackers.
- `saturation`: eight defenders, forty high-rate reactive/approximate attackers.
- `coordinated_split`: reserve activation and separated scripted sectors.
- `noisy_partial_observation`: missed detections, noise, delay, and packet loss.
- `zero_shot_large`: twelve defenders and sixty coordinated attackers.

Each file recursively overrides `default.yaml` and may change maximum
dimensions; spaces are therefore created only after the resolved config loads.

