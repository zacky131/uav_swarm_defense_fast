# Stage 3 Measurement Hardening

## Contact semantics

Stage 2's `collision_count` was not a count of collision starts. It accumulated
the number of defender pairs in contact on every simulation step. It remains as
a deprecated alias for `collision_pair_steps`.

Stage 3 reports:

- `unique_collision_events`: pair transitions from separated to in-contact;
- `collision_pair_steps`: number of unordered contacting pairs summed over
  simulation steps;
- `collision_contact_time_seconds`: `collision_pair_steps × dt`;
- `episodes_with_collision`: binary episode indicator;
- `minimum_defender_defender_separation`: minimum active-pair distance.

Persistent contact therefore produces one event and multiple pair-steps.
Separation followed by recontact produces a second event. Pairs are canonical
unordered tuples, so no pair can be double counted.

Stage 2's `boundary_violations` remains as a deprecated alias for defender
boundary-contact steps. Stage 3 separates:

- `boundary_entry_events`: defender transitions into boundary contact;
- `boundary_violation_steps`: contacting defenders summed over steps;
- `boundary_contact_time_seconds`: `boundary_violation_steps × dt`.

Both active-contact sets are cleared on episode reset. Regression tests cover
persistent contacts, recontact, simultaneous pairs, canonical pair counting,
boundary entries versus occupied steps, and reset.

## Normalized exposure

Collision contact fraction divides pair-contact time by episode duration times
the maximum number of unordered defender pairs. Boundary contact fraction
divides defender-contact time by episode duration times defender capacity.
These dimensionless fractions support comparisons across episode lengths and
populations.

## Stage 3 checkpoint selection

Every new Stage 3 method uses one constrained rule:

```yaml
mode: constrained
primary_metric: mean_interception_rate
maximum_collision_contact_fraction: 0.02
maximum_boundary_contact_fraction: 0.05
tie_breakers:
  - mean_unique_collision_events
  - mean_boundary_entry_events
  - earlier_global_step
```

A feasible checkpoint always ranks above an infeasible checkpoint. Feasible
checkpoints maximize validation interception, then minimize the declared safety
tie breakers. If no checkpoint is feasible, selection minimizes summed
constraint excess before applying the same tie breakers. `best_constrained.pt`
and the compatibility alias `best_mission.pt` store the selected policy.
Stage 2.7's penetration/collision score remains available under
`mode: legacy_score` for reproducing frozen runs.

## Latency terminology

The synchronized CPU/CUDA protocol is documented in
`stage3_inference_benchmark_protocol.md`. Batch-1 and batch-4 total latency are
reported as deployment-oriented synthetic measurements. Batch-1,024 per-agent
time is explicitly an amortized throughput number, not deployment latency.
