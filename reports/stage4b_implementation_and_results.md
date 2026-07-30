# Stage 4B Implementation and Results

## Scope and information boundary

Stage 4B was executed on branch `stage4b-target-curriculum` from source commit
`913bff486bb5badf9f651f6f35830beb6ccb2b8c`. Package version remains `0.4.0`.
The work adds target-only allocation; it does not add roles, learned reserve
activation, deployment decisions, or a reachability novelty claim.

The high-level actor receives only its flattened local structured observation,
local valid-target mask, previous assignment, and assignment age. Hidden or
packet-dropped attacker state is neither reconstructed nor inserted into actor
features. The centralized simulator is used by the offline teacher and reward
accounting, not by the deployed actor.

Stage 4B development, validation, sealed, and OOD seeds are pairwise disjoint
and disjoint from all Stage 3/4 partitions. Trainers reject sealed/OOD seed
files. Because scientific gates failed, Stage 4B sealed and OOD files were not
opened by an evaluator.

## Implemented components

- Actor-safe `AssignmentContext`, assigned-target relation indicator, local
  observed-track kinematic prior, and bounded learned residual.
- Deterministic observable Hungarian teacher with distance, relative velocity,
  urgency, switching, conflict, and minimum-dwell costs.
- Manifested compressed demonstration dataset with canonical content digest.
- Capacity-compatible pointer actor with previous-target conditioning,
  separately biased no-target logit, and strict local masks.
- Episode-disjoint balanced behavior cloning and deterministic checkpoint
  restore.
- Target-only option buffer, duration-aware GAE, termination/truncation
  bootstrap, categorical PPO, actor/critic optimizers, and checkpoint
  provenance.
- No-target curriculum, annealed teacher mixing, per-action provenance,
  minimum dwell, entropy regularization, bounded coordination shaping, and a
  no-shaping ablation.
- Joint target PPO plus a separate low-rate motion optimizer, observed-guidance
  auxiliary loss, and frozen-reference compliance retention.
- Validation statistics, isolated inference benchmark, checkpoint hashes, and
  failed-gate launch guard.

## Phase decisions

| Phase | Evidence | Decision |
|---|---|---|
| 1v1 compliance | Three seeds at 1.000 interception; compliance 1.000; alignment 0.991–0.992 | Pass |
| One-defender multi-attacker | Assigned captures exceed wrong captures in all seeds; alignment ~0.979 | Pass |
| Hungarian teacher | Mean interception 0.937 versus H0 0.949; compliance 0.691–0.728 | Fail mission gate |
| Behavior cloning | Top-1 0.863–0.867; valid action 1.000; no-target 0.103 | Pass imitation gate |
| H2 end to end | Interception 0.948 versus H0 0.968; collision 0.828 versus 0.680 seconds | Fail |
| H3 target PPO | Three finite seeds; mean validation 0.942 versus paired H0 0.949 | Fail performance gate |
| H4 joint | Frozen seed-0 validation 0.943 versus H0 0.968 | Fail |
| Five-seed primary | Prerequisites failed | Not opened |
| Stage 4B OOD | H4 not eligible for freeze | Not opened |

The three H3 validation values are 0.955, 0.902, and 0.968. Their paired H0
values are 0.968, 0.913, and 0.965. The mean paired effect is -0.00722 with a
training-seed bootstrap interval spanning -0.01333 to 0.00333. Although all
PPO runs are finite and non-collapsed, seed-to-seed mission performance is not
strong enough for a hierarchy claim.

The seed-0 no-coordination-shaping ablation reaches 0.961 development
interception. The shaped H3 seed-0 development result before joint tuning was
not retained as a positive ablation result, and neither variant clears the
validation gate.

## Assignment and safety findings

The learned allocators select only valid local actions and no longer collapse
to 100% no-target. H3 deterministic validation no-target frequencies are
0.314, 0.275, and 0.399. Teacher agreement is 0.532–0.569 and action
compliance 0.685–0.717.

The remaining failure is coordination: H3 duplicate assignments average
321.36, 363.10, and 273.98 per episode. Urgent-unassigned counts improve
relative to the assignment-free diagnostic, but independent per-defender
categoricals do not enforce one-to-one matching. H3 collision contact is
0.836, 0.544, and 0.700 seconds versus paired H0 0.680, 0.924, and 0.756;
the safety direction is inconsistent and does not compensate for the mission
deficit. No formal safety guarantee is claimed.

## Computation and reproducibility

The target pointer has 23,042 parameters. Seed-0 BC inference for four
defenders takes 0.1645 ms on CPU and 0.2404 ms on CUDA on the preflight host;
GPU launch overhead dominates this small batch. The dataset contains 2,432
decisions from 30 development episodes and has canonical SHA-256
`a0996d857c4774975a9fabd2ab4cba6abd5ee09f689c4456415ed0f2a43bbfb8`.
All retained checkpoint hashes are recorded separately.

## Limitations

- The low-level compliance curriculum is supervised observed-guidance
  fitting, not an on-policy low-level PPO run. Its losses and gradient norms
  are finite, but it does not satisfy a literal low-level-PPO diagnostic
  requirement.
- H2 was evaluated end to end for one verified seed; its imitation metrics
  were replicated for three seeds.
- H4 was screened and validated only for seed 0 because it failed before the
  five-seed gate.
- The 0.02 target blend is enough to expose assignment identity but too weak
  to reliably improve mission behavior; larger blends caused severe
  collision-contact and interception regressions.
- Independent categorical defenders cannot express global assignment
  exclusivity, explaining persistent duplicates.
- Stage 4B sealed and OOD performance is unknown by design.

The independent frozen Stage 4 H0 OOD matrix is complete for training seeds
0–4: 5,000 episodes across ten capacity/resource-event cases. Fixed-capacity
mean interception ranges from 0.911 to 0.959. The tested switching heuristic
is rejected because its paired effect is -0.203 for one failure and -0.235 for
two failures. This evidence did not participate in Stage 4B selection.

## Release decision and recommendation

Stage 4B is an explicit negative scientific freeze. Package version remains
`0.4.0`; no `stage4-v0.4.0` tag is created or moved.

The recommended next experiment is simpler and narrower: retain the compliant
motion controller, use the observable Hungarian optimizer directly or distill
it into a structured matching model with an explicit one-to-one constraint
(for example, masked Sinkhorn/bipartite matching), and validate whether
stronger target influence can improve motion without persistent contact.
Target-only PPO should not be extended with roles or reserve decisions until
that structured allocator beats H0.
