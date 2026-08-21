# Same-scenario qualitative figure caption

Descriptive same-scenario example for common-test seed `6250` using the frozen training-seed-0 canonical k=1, canonical k=2, and all-valid checkpoints. The seed was selected before trajectory inspection by minimizing the summed absolute deviation of the three scalar episode outcomes from their respective seed-0 common-test means; ties use the lowest immutable seed. Every policy receives the same initial condition. Blue circles/paths are defenders, red triangles/paths are attackers, black is the protected line, crosses mark interceptions, and P markers mark penetrations. Green segments are retained defender-to-defender (DD) edges and amber segments are retained attacker-to-defender (AD) edges at 25%, 50%, and 75% of each resolved episode. This one episode is descriptive and is not evidence of general causality.

- k1: 12 intercepted, 0 penetrated; snapshot steps [50, 101, 152].
- k2: 10 intercepted, 2 penetrated; snapshot steps [52, 104, 155].
- all_valid: 10 intercepted, 2 penetrated; snapshot steps [48, 97, 146].
