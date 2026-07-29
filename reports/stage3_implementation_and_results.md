# Stage 3 Implementation and Results

## Scope and provenance

Stage 3 branches from immutable `stage2-v0.2.2` commit
`7098e9b106bc5c64d068d9e9e21e55246656eed1`. It evaluates structured set and
graph representations under the unchanged Stage 2.7 PPO/GAE/truncation,
pre-tanh action, masking, optimizer, scheduling, and transfer machinery.
Package 0.3.0 introduces schema-3.0 graph checkpoints while retaining explicit
load compatibility for frozen schema-2.x baselines.

## Engineering results

- Collision starts, persistent pair occupancy, and contact duration are
  separate metrics; boundary entries and occupied defender-steps are likewise
  separate.
- Stage 3 checkpoints maximize validation interception subject to collision
  contact fraction at most 0.02 and boundary contact fraction at most 0.05.
- Local observations decode into masked ego, teammate, attacker, and asset
  tensors. DeepSets, attention, generic relation, observed-reachability
  relation, and deterministic top-k encoders share one policy-head interface.
- Defender-defender and defender-attacker relations use distinct learned edge
  encoders and two residual, layer-normalized message-passing layers.
- A global graph team critic is available only on the CTDE path. The actor
  interface cannot receive the global state or global graph.
- Schema 3.0 records feature/relation dimensions, embedding sizes, depth,
  aggregation, attention, pruning, normalization formulas, and action shape.
  Graph actors and graph critics can rebuild at compatible entity capacities.
- CPU/CUDA actor and critic benchmarks synchronize every timed operation and
  distinguish deployment-sized total latency from batch-1,024 amortized
  throughput.
- Training, sealed evaluation, OOD evaluation, sparsity intervention,
  performance benchmarking, hierarchical statistics, hashing, and archiving
  have guarded reproducible launchers under `scripts/`.

## Information-boundary audit

The actor uses only one defender's masked structured observation. Hidden
attackers, hidden teammates, and packet-dropped teammates do not change its
flattened input. Actor-derived penetration and reachability quantities use
observed positions and velocities, including configured sensor noise and track
age. `env.state()` is reserved for centralized critics.

Two early experiment batches were invalidated rather than selected:

1. `stage3_invalidated_privacy_*` revealed that derived summaries used hidden
   global state.
2. `stage3_invalidated_edge_embedding_*` revealed that raw edges bypassed the
   configured learned edge embedding.

Both defects were fixed, regression-tested, and all audited screening runs were
restarted. Invalidated runs are excluded from every statistic and archive.

## In-distribution results

The controlled encoder screen and validation-only retention decision are
reported in `stage3_encoder_screening.md`. On the sealed 100-scenario
partition, the five-seed distance relation actor is the primary result at
0.844 [0.776, 0.899] interception, versus 0.309 for frozen IPPO, 0.459 for
DeepSets, 0.478 for full reachability, and 0.546 for reachability top-k.
Distance improves over DeepSets by 0.385 [0.215, 0.610] in paired
training-seed analysis.

The three-seed graph actor+graph critic reaches 0.887 [0.864, 0.905], while a
flat actor with graph critic reaches only 0.211. This supports an actor/critic
interaction but remains exploratory because it lacks the five primary seeds.
The conditional ten-seed reachability confirmation was not triggered:
reachability was not the main positive result at the validation gate.

## OOD results

Population, dynamics, attacker-strategy, and observation/communication
robustness results are reported in `stage3_generalization.md`. Flat checkpoint
omissions at changed capacities are structural incompatibilities, not failed
rollouts and not coerced comparisons. Distance relation is strongest in all
eight enumerated OOD configurations: 0.853–0.919 across the four population
tests and 0.786–0.828 across dynamics, attacker strategy, sector, and combined
observation-robustness tests. These results bound the tested capacities only.

## Safety results

All safety tables use event/contact semantics from
`stage3_measurement_hardening.md`. High-interception checkpoints that violate a
declared contact constraint remain diagnostic checkpoints and cannot become
`best_mission.pt`. On sealed evaluation, distance relation has 2.02 unique
collision starts and 1.37 contact seconds per episode, versus 0.94 and 0.63
for DeepSets. Its mission improvement therefore comes with increased contact
exposure. It also exceeds a 0.05 boundary-contact fraction in four OOD
configurations; the validation threshold is a selection constraint, not a
safety guarantee.

## Computational results

Parameter allocation, synchronized latency distributions, memory, rollout
throughput, and PPO update throughput are reported in
`stage3_performance_benchmark.md`. Sparse policy edges are not called
communication messages. The padded implementation may reduce retained graph
degree without reducing dense tensor execution; any such negative result is
preserved in `stage3_sparsity_study.md`. Distance's actor batch-1 latency is
351 µs on one-thread CPU and 889 µs synchronized on CUDA, compared with
21.5 µs and 72.2 µs for flat IPPO. Its batch-4 CUDA call remains below 1 ms.
Reducing logical retained edges from 5.93 to 3.83 does not reduce the roughly
63.1 MB CUDA peak or improve latency.

## Negative results

Learned attention was weak in the one-seed screen and did not advance. Dense
full relation encoding was competitive but did not beat distance pruning at
the retention gate. Early DeepSets peak interception violated the collision
constraint and was not selected. Full reachability has two collapsed seeds;
top-k has two collapsed and three strong seeds, with a wide 0.251–0.841
five-seed interval. Reachability semantics do not beat geometric distance.
Logical graph sparsity provides no physical compute saving in the padded
implementation. The actor/critic ablation preserves strong and weak
combinations without promoting its three-seed result to the primary claim.

## Scientific claim boundary

Stage 3 supports only this claim:

> Structured set and graph representations are evaluated under controlled PPO
> training to determine the contribution of relational encoding, reachability
> edge semantics, and tactical sparsity in fixed-team UAV swarm defense.

It does not claim uncertainty-aware reachability, causal graph learning,
learned sparse communication, formal safety, hierarchical allocation,
zero-shot scalability beyond tested populations, or real-world deployment.
