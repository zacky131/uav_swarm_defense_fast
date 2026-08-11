# Stage 3 Actor/Critic Ablation

## Design

The retained full reachability actor is crossed with the frozen M2 team-value
critic and the new capacity-independent graph team critic. A flat actor with
the same graph critic isolates the critic contribution:

| Combination | Actor parameters | Critic parameters | Total |
|---|---:|---:|---:|
| Reachability actor + M2 team-value critic | 70,420 | 48,513 | 118,933 |
| Flat actor + graph team critic | 64,516 | 45,289 | 109,805 |
| Reachability actor + graph team critic | 70,420 | 45,289 | 115,709 |

Every combination uses the same MAPPO/PPO implementation, rollout budget,
optimizer settings, validation seeds, and constrained checkpoint rule.

## Three-seed bridge result

The table reports the validation interception of each selected
`best_mission.pt`, not the unconstrained peak:

| Combination | Seed 0 | Seed 1 | Seed 2 | Mean | All selected feasible |
|---|---:|---:|---:|---:|---|
| Reachability actor + M2 critic | 0.5050 | 0.5300 | 0.1575 | 0.3975 | yes |
| Flat actor + graph critic | 0.4675 | 0.2725 | 0.2175 | 0.3192 | yes |
| Reachability actor + graph critic | **0.8100** | **0.7700** | **0.8050** | **0.7950** | yes |

The graph critic alone does not rescue the flat actor. The graph actor with M2
critic is unstable across these three training seeds, while the joint graph
actor/graph critic is both much stronger and more consistent at the bridge
gate. This is evidence of an actor/critic interaction, not proof that the
critic alone explains the gain.

## Fixed-team result

The 500,000-step fixed-team transfer uses three seeds for both additional
critic controls. Selected validation interception is:

| Combination | Seed 0 | Seed 1 | Seed 2 | Mean | All selected feasible |
|---|---:|---:|---:|---:|---|
| Flat actor + graph critic | 0.4167 | 0.1417 | 0.1350 | 0.2311 | yes |
| Reachability actor + graph critic | **0.9067** | **0.9100** | **0.8750** | **0.8972** | yes |

The primary five-seed reachability/M2 runs supply the matching actor baseline.

## Sealed-test result

| Combination | Training seeds | Interception, mean [95% CI] | Perfect defense | Return |
|---|---:|---:|---:|---:|
| Reachability actor + M2 critic | 5 | 0.478 [0.211, 0.745] | 0.056 | -1.69 |
| Flat actor + graph critic | 3 | 0.211 [0.115, 0.397] | 0.000 | -7.62 |
| Reachability actor + graph critic | 3 | **0.887 [0.864, 0.905]** | **0.297** | **7.18** |

Across the three aligned seeds, GAC improves interception over G4/M2 by 0.309
[0.098, 0.731] and over flat-actor GC by 0.676 [0.495, 0.783]. It also raises
contact exposure: versus G4/M2, collision contact time increases by 0.91
[0.38, 1.75] seconds per episode.

## Interpretation

The critic uses the global graph only during CTDE training. The decentralized
actor interface and deployment latency remain local. No actor receives
privileged critic nodes or edges. The GAC evidence is limited to three seeds
and remains exploratory; it is not substituted for the five-seed G2 primary
claim.
