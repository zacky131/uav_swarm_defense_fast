# Journal scalability-extension implementation audit

## Scope and frozen baseline

- The retained deployment method is the Stage 3 distance-pruned local relation actor with
  parameter sharing. Its centralized M2 team-value critic is used only during MAPPO training.
- `stage3-v0.3.0^{}` resolves to
  `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`. This extension does not move or replace it.
- Stage 4, 4B, and 4C implementations remain outside the primary comparison.

## Reusable implementation

### Actors and critics

- `DeepSetsActorEncoder` provides masked permutation-invariant entity pooling.
- `RelationActorEncoder` supports full, distance-pruned, and reachability-augmented relations.
- Distance pruning is deterministic and independently retains teammate and attacker relations.
- `relation_reachability_topk` uses only locally observed tracks; oracle reachability is blocked
  by the ordinary training and evaluation entry points.
- M2 is the existing centralized flat team-value critic. Its tensor shape depends on padded
  capacity during training, but it is discarded for decentralized actor-only transfer.

### Capacity, masks, and padding

- Environment arrays, observation spaces, and centralized state use configured maximum
  capacities. Active defender and attacker masks distinguish the sampled episode population.
- Graph checkpoint schemas store feature semantics and network dimensions but deliberately omit
  entity capacity. Existing tests cover actor-only restoration across capacities.
- A frozen Stage 3 structured actor can therefore execute at a different capacity when action
  semantics, feature dimensions, normalization definitions, and relation schema are unchanged.
- Old flat IPPO and flat-actor M2 checkpoints require their exact Stage 3 observation layout.
  They are limited to 4/12 evaluation. Newly trained mixed flat controls use one fixed 8/40
  padded layout and can be compared across active populations within that layout.

### Evaluation and baselines

- `evaluate_checkpoint` already writes deterministic per-episode raw metrics and aggregate JSON.
- `AssignmentPolicy` implements the observable Hungarian heuristic with kinematic guidance.
- `RandomPolicy` supplies the sanity control.
- Stage 3 already contains population OOD, dynamics, attacker-strategy, sector, noise, missed
  detection, communication delay, inference-latency, graph-sparsity, safety, and hierarchical
  seed-level analysis machinery. The journal scripts reuse the underlying environment and actor
  evaluator instead of reimplementing policy semantics.

### Existing metrics

The environment already records interception, penetrations, perfect defense, return,
interception time, collision starts, collision pair-steps, collision contact seconds, episodes
with collision, minimum active-defender separation, boundary entries, boundary contact seconds,
energy consumption, active-defender time, distance, graph density, and environment step timing.
The extension derives energy per interception only from per-episode raw counts.

## Added for this extension

- Four seed partitions at 9100--9499, disjoint from every earlier repository partition.
- Deterministic balanced rotation over 3/8, 4/12, 5/16, and 6/24 during mixed training, with
  common 8/40 padding. The 8/40 condition is absent from training and validation configs.
- Equal-population-weight checkpoint validation over the four sampled populations.
- An explicit sensor `observation_delay_steps` mechanism. A two-step condition initially exposes
  empty tracks and then observations from two transitions earlier; it is distinct from delayed
  teammate communication.
- Isolated OOD configs for speed ratio, wave timing, split attackers, Apollonius attackers,
  sector concentration, observation noise, observation delay, and missed-detection dropout.
- Protected test/OOD guards requiring a hashed method-freeze manifest.
- Unique-directory checks and resolved config, Git, package, hardware, seed-file, and checkpoint
  provenance for final evaluations.
- Training-seed-level descriptive/bootstrap statistics and required paired differences.
- A separately trained full-relation condition, kept distinct from the frozen-weight
  no-pruning intervention applied to the distance-trained actor.
- CSV/LaTeX table and PDF/PNG Matplotlib figure generators.

## Protocol boundaries

- Population claims are bounded to 3/8, 4/12, 5/16, 6/24, and 8/40.
- The no-pruning and top-k changes are frozen-weight pruning interventions unless separately
  trained and labeled; they are not evidence about a new learned architecture.
- CPU full-team latency is total batch latency. Per-agent latency is explicitly reported as an
  amortized division. CUDA measurements are synchronized.
- Candidate and retained relation counts in the scaling benchmark are population upper bounds
  with all active attackers observed; dynamic masked counts may be lower and are not relabeled as
  exact per-transition counts.
- Training seed is the independent learned-policy replicate. Episodes are averaged within a
  training seed before across-seed inference.
- No formal safety, learned communication, optimal assignment, hardware validation, real-world
  readiness, or unrestricted scalability claim is supported.

## Work intentionally not completed automatically

Long training, protected test evaluation, OOD evaluation, computational benchmarking, final
statistics, and result figures remain manual foreground work. The extension must not be described
as empirically complete until every retained learned method has all five seeds under the matched
protocol and the freeze guard has been created.
