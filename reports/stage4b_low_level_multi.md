# Stage 4B.3 Multi-Attacker Target Compliance

One defender faced six simultaneous direct attackers and was externally
assigned the farthest currently visible target. The purpose is compliance, not
mission optimality: this intentionally opposes nearest-target behavior.

| Training seed | Interception | Assigned captures | Wrong captures | Compliance | Distance reduction | Action alignment |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.117 | 0.54 | 0.16 | 0.510 | 51.532 | 0.980 |
| 1 | 0.127 | 0.58 | 0.18 | 0.533 | 51.507 | 0.979 |
| 2 | 0.123 | 0.52 | 0.22 | 0.463 | 54.183 | 0.979 |

Assigned-target captures exceed wrong-target captures for every seed, the
deterministic action responds strongly to target changes, and action alignment
with the observed-track target command is stable. Overall interception is low
because one defender cannot cover six simultaneous threats and is deliberately
sent to a far target. This result is not promoted as mission performance.

Gate decision: pass for target compliance. Proceed to the multi-defender
Hungarian-teacher gate.
