# Stage 2.7 Implementation and Results

## 1. Implementation changes

Stage 2.7 adds transfer initialization distinct from resume, four controlled
MAPPO critic designs, a stable layout-inspection CLI/hash, collision-aware
checkpoint selection, separate best-mission and best-interception checkpoints,
expanded safety/coordination metrics, hierarchical statistics, performance
benchmarking, and reproducibility packaging. No graph policy, graph critic,
message passing, deployment action, hierarchical controller, or MPC was added.

## 2. Critic variants

M1 concatenates centralized state and local ego features. M2 maps centralized
state to one shared team value and broadcasts it to active defenders. M3 adds
serializable training-only running normalization to M1 and freezes it in
evaluation mode. M4 separately encodes and masked-mean-pools defender and
attacker entities, then combines those pools with ego and asset features. M4 is
an entity-pooled MLP diagnostic, not a graph model.

## 3. Transfer modes

`none`, `actor_only`, and `actor_and_critic` are supported. Transfer verifies
environment layout, action shape/range, algorithm, and—for full transfer—critic
variant. A new phase starts at global step and PPO update zero, resets both
optimizers and schedule thresholds, restarts linear learning-rate annealing at
the configured fine-tuning rate, and records the resolved parent path and
SHA-256. Actor-only leaves a freshly initialized critic. Resume remains the
separate exact-restoration path.

## 4. Bridge scenario definition

Phase A has four active defenders, 20 attacker slots, six scheduled direct
attackers in two waves, full sensing, no noise/delay/loss, 3.0 capture radius,
and a motion-only shared reward. Heuristic calibration on 50 disjoint seeds
gave random 0.220 interception, assignment 0.583 with 3.20 collisions, and
earliest-penetration 0.723 with 61.56 collisions. This provides headroom and a
clear safety trade-off.

## 5. Fixed-team scenario definition

The final task has four active defenders, 20 attacker slots, 12 scheduled
attackers in three direct/reactive/direct waves, range-limited sensing and
communication, 450 simulation steps, and motion-only shared team reward.
Phase B keeps the same structure while using eight direct/reactive attackers,
two waves, a 2.2 capture radius, and moderately limited sensing.

## 6. Structural compatibility evidence

All three phases have:

| Property | Value |
|---|---:|
| Flat actor observation | 372 |
| Ego features | 14 |
| Centralized state | 248 |
| Motion action | 2 |
| Maximum defenders | 4 |
| Attacker slots | 20 |
| Layout SHA-256 | `ee38bfa2555d69c2a215dbe7b18c50c4f377919db6de87f8b6c4f20a18adc023` |

The compatibility regression test compares layouts, hashes, state/action
dimensions, entity capacities, and the motion-only contract.

## 7. Training budgets

Critic-screening and Phase-A bridge runs completed 150,000 environment
transitions. Phase-B bridge runs completed 200,000. Every primary final
condition completed exactly 500,000 transitions and 245 PPO updates for each
of seeds 0–4. Validation was evaluated approximately every 50,000 transitions;
the final requested step was always evaluated. No run was extended because
the evidence did not justify a costlier one-million-transition sweep.

## 8. Seed partitions

Bridge validation, bridge held-out test, and bridge difficulty use the disjoint
`5000`-, `5100`-, and `5200`-series partitions. Final validation uses 30 seeds
`3000`–`3029`. The previously exposed diagnostic partition `3100`–`3159` is
preserved but not used for the freeze. A new sealed final partition of 60 seeds
`3300`–`3359` was used only after selection decisions. The trainer loads
validation seeds and checks disjointness but never evaluates final-test seeds.

## 9. Critic-screening results

On seed 0, best validation mission scores were M1 0.389, M2 0.518, M3 0.509,
and M4 0.548. M2 and M4 were retained before held-out evaluation. Across three
seeds, M2 achieved validation mission 0.454 and held-out interception 0.588;
M4 achieved 0.351 and 0.499. M2 was selected because it was more stable,
matched shared-reward semantics, used 48,513 critic parameters versus M1's
50,305, and maintained comparable throughput. The detailed table is in
`stage27_mappo_critic_screening.md`.

## 10. Bridge results

All five IPPO Phase-A and M2 MAPPO Phase-A seeds completed. Phase-A learned
checkpoints demonstrated that the fixed-layout task was learnable. Direct
Phase-A-to-final transfer was then tested, but validation and an exposed
diagnostic partition showed a substantial difficulty discontinuity. The
structurally identical Phase B was introduced without new reward shaping.

## 11. Scratch versus transfer results

On the sealed final partition, five-seed IPPO scratch interception was
0.130 ± 0.031 versus 0.293 ± 0.074 for Phase-B full transfer. The paired
seed-level improvement was 0.163 with bootstrap 95% CI [0.095, 0.225].
MAPPO scratch was 0.119 ± 0.016 versus 0.201 ± 0.086 for full transfer, an
improvement of 0.083 [0.008, 0.151].

## 12. Actor-only versus full transfer

MAPPO actor-only reached 0.197 ± 0.090 interception and full transfer reached
0.201 ± 0.086. Their paired difference was 0.004 [-0.104, 0.093], which is
not practically decisive. Actor-only averaged 2.34 collisions versus 3.39 for
full transfer and is the safer transfer default when a task changes critic
semantics. Full transfer remains the specified primary comparison.

## 13. IPPO versus MAPPO

IPPO Phase-B transfer was the strongest learned baseline: 0.293 mean
interception versus 0.201 MAPPO full and 0.197 MAPPO actor-only. Selected M2
improved MAPPO bridge stability and direct fixed-task transfer over scratch,
but did not close the IPPO gap. This is evidence about this fixed task and
training budget, not a general ranking of the algorithms.

## 14. Heuristic comparisons

On the sealed final scenarios, random achieved 0.042 interception, nearest
0.340, reachability-greedy 0.353, earliest-penetration 0.465, and assignment
0.500. Every learned five-seed family reliably exceeded random in paired
scenario analysis. The best learned seed, IPPO Phase-B seed 0, reached 0.382,
approaching but not equaling assignment. The learned five-seed mean was 0.293.

## 15. Collision and safety analysis

| Method | Interception | Collisions | Minimum separation | Boundary violations |
|---|---:|---:|---:|---:|
| IPPO scratch | 0.130 | 0.49 | 8.91 | 2.64 |
| IPPO Phase-B transfer | 0.293 | 3.34 | 1.50 | 19.18 |
| MAPPO scratch | 0.119 | 0.57 | 10.27 | 2.92 |
| MAPPO full transfer | 0.201 | 3.39 | 3.99 | 15.61 |
| MAPPO actor-only | 0.197 | 2.34 | 6.42 | 8.92 |

The performance gain comes with more aggressive pursuit, distance, boundary
exposure, and collision risk. Assignment reached 0.500 with 5.05 collisions;
nearest and reachability-greedy incurred 1,029.63 and 784.00 collisions.

## 16. Training diagnostics

The final ten-update averages were finite for all runs. Approximate KL ranged
from 0.00063 to 0.00134, clip fraction from 0.0022 to 0.0083, normalized
advantage variance was 1.0, and action saturation stayed below 0.011.
Explained variance ranged from 0.740 to 0.898. Mean terminal actor/critic
gradient norms remained below 0.60/0.21. All primary runs completed 245
updates without numerical interruption.

## 17. Validation-to-test gaps

Mean validation-minus-sealed-test interception gaps were 0.026 for IPPO
scratch, 0.028 for IPPO Phase-B, 0.026 for MAPPO scratch, 0.035 for MAPPO
full, and 0.023 for MAPPO actor-only. Reporting both validation and sealed
results prevents optimistic checkpoint-selection performance from being
presented as final performance.

## 18. Statistical confidence intervals

Seed-level bootstrap 95% intervals were [0.106, 0.154] for IPPO scratch,
[0.235, 0.351] for IPPO Phase-B, [0.108, 0.132] for MAPPO scratch,
[0.136, 0.267] for MAPPO full, and [0.128, 0.269] for MAPPO actor-only.
Scenario-paired five-seed-mean improvements over random were respectively
0.088, 0.251, 0.077, 0.160, and 0.155, with every 95% interval above zero.

## 19. Parameter counts

The shared actor has 64,516 parameters. The final 128×128 network critics have
64,385 parameters for IPPO local value, 50,305 for M1, and 48,513 for selected
M2. The 64×64 screening M4 had 104,705 parameters and was less stable despite
its larger capacity.

## 20. Runtime and memory

Controlled CUDA measurements gave 694/717/731 rollout environment steps per
second for IPPO/M1/M2 and 5.69/9.96/10.07 PPO updates per second. Synchronized
actor latency was about 0.071 µs per agent; critic latency was 0.031–0.036 µs
per agent. Peak logged GPU allocation was 71–75 MB and benchmark process RSS
was about 1.1 GiB. Concurrent five-seed wall time is retained per run but is
not used as a controlled method comparison.

## 21. Checkpoint hashes

Each Stage 2.7 run preserves `best_mission.pt`, `best_interception.pt`, and
`latest.pt`. Their 147 SHA-256 entries are in
`stage27_checkpoint_hashes.sha256`. Final primary checkpoints are under:

- `runs/stage27_ippo_fixed_{scratch,phaseb_full}_seed0..4/checkpoints/`
- `runs/stage27_mappo_fixed_{scratch,full_transfer,actor_only}_seed0..4/checkpoints/`

The transfer parent path/hash and reset metadata are also embedded in each
transferred run manifest and checkpoint.

The compact reproducibility bundle is
`artifacts/stage27_reproducibility.tar.gz`; it contains final source, tests,
configs, reports, evaluation outputs, run manifests/metrics, and the three
canonical checkpoints per run while excluding TensorBoard and periodic
checkpoints.

## 22. Git commit and tag

The implementation starts from immutable Stage 2.6 commit `24615b5`, tagged
`stage2-v0.2.1`. The accepted tree is frozen by the commit carrying this report
and annotated tag `stage2-v0.2.2`; the prior tag is not moved. Resolve the exact
freeze object with `git rev-parse stage2-v0.2.2^{commit}`.

## 23. Known limitations

Five training seeds still give wide intervals for MAPPO transfer. The strongest
learned mean remains below assignment, perfect-defense rate is zero, and
collision/safety performance is not operationally sufficient. The planar
kinematics, scripted attackers, approximate sensing/communication, shared
reward, and deterministic test actions limit generalization. No formal
significance model beyond paired bootstrap/effect summaries is claimed.

## 24. Deviations from the specification

IPPO direct Phase-A full transfer was run as a diagnostic, then replaced as the
primary transfer baseline by the recommended three-phase curriculum because
the fixed-task discontinuity remained large. IPPO actor-only was omitted under
the allowed compute-saving option. Training stopped at 500,000 transitions
rather than extending to one million. The old `3100` test file is preserved as
an exposed diagnostic partition; a new never-selected `3300` freeze file
provides the final evidence. Training manifests necessarily record the
pre-freeze parent Git commit because experiments preceded the final commit;
the archive preserves the exact final source/configuration tree and this is not
represented as a clean-commit training provenance claim.

## 25. Recommendation for Stage 3

Use IPPO Phase-B full transfer as the strongest fixed-team actor baseline and
M2 team-value MAPPO as the non-graph CTDE control. Keep the exact final
environment, reward, actor capacity, 500,000-transition budget, validation
partition, sealed-test partition, mission score, and five training seeds.
Stage 3 may then introduce graph structure only in a controlled critic/actor
ablation, with collision risk and assignment performance retained as explicit
comparators.

The scientific claim is limited to a reproducible curriculum-transfer
evaluation of parameter-shared IPPO and MAPPO for fixed-team multi-wave UAV
swarm defense, including centralized-critic diagnosis, actor-only versus full
transfer, held-out testing, and safety-aware analysis.
