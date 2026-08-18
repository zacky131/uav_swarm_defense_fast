# KBS final strengthening audit

## Scope and repository state

The audit was performed on branch kbs-final-strengthening with
paper/manuscript_rev1.tex as the primary manuscript. The worktree contains earlier uncommitted
research-stage changes, so reports/kbs_final_method_freeze.json records file hashes in addition to
the repository base commit.

## Complete and reusable evidence

- Five selected checkpoints exist for each learned method: curriculum-matched Flat+M2, DeepSets,
  Distance without derived threat features, Distance Relation, Reachability Top-k,
  MAGAT-inspired PPO, and CASEC-inspired sparse PPO.
- The canonical 4-defender/12-attacker common test is complete for all central learned methods.
- The matched Flat/Distance actor crossed with M2/GraphCritic factorial is complete.
- MAGAT and CASEC have complete five-checkpoint evaluations for all eight existing OOD conditions.
- Five-seed training logs contain common PPO diagnostics. MAGAT logs attention diagnostics; CASEC
  logs score, proxy, auxiliary-loss, and distance-selection-overlap diagnostics.
- Controlled actor latency measurements exist for DeepSets, Distance, MAGAT, and CASEC.
- Per-episode safety metrics distinguish collision starts, pair-steps, contact duration,
  episodes with collision, minimum separation, and boundary contact.

## Evaluation-only work

- One prospectively untouched 400-scenario primary-task manifest and exactly one evaluation of
  every frozen checkpoint and the Hungarian comparator.
- OOD checkpoint-level uncertainty and paired training-seed differences from existing episode CSVs.
- Population/workload characterization from frozen configs and existing OOD episodes.
- Deeper training-selector associations from existing logs.
- Seed-level mission-safety and control-period utilization analyses.
- Evaluation of future frozen top-k checkpoints on common and confirmatory manifests.

## Training work

The only new training requested is the focused top-k sensitivity study: k=1, k=4, and all-valid,
five seeds each, using the canonical bridge and final budgets. The existing k=2 checkpoints are
reused. No top-k training was launched by this audit.

## Methodological ambiguities resolved or retained

1. The old Geometry-only label is imprecise. The implementation preserves the 14-dimensional
   attacker schema and zeros indices 7:10: penetration time, urgency, and reachability margin.
   Actor parameters therefore remain unchanged. The final label is Distance without derived threat
   features.
2. All-valid can use the existing relation_full encoder: it has the same entity encoders, typed
   generic edges, message layers, and actor head as Distance, but applies no top-k mask.
3. Training seed is the independent learned-policy replicate. Episode-paired results are descriptive.
4. Existing KBS follow-ups reused a previously observed common test. The new confirmatory manifest
   must be committed before first access and must never be used for selection or tuning.
5. Population cases jointly change defender count, attacker count, wave schedule, horizon, and
   attacker modes. They are population/workload stress tests, not a causal scaling curve.

## Execution-time information finding

The actor is not strict-local and is not communication-free. It uses local sensing and local
tracking, but it also receives simulator-maintained assignment/role information, communication-
derived teammate visibility, attacker group ID, spawn progress, and cumulative mission outcomes.
The centralized critic state remains training-only. The accurate deployment wording is:

> decentralized CTDE execution with local sensing/tracking and mission-level shared information,
> without a learned inter-agent communication module.

The complete feature-by-feature classification is in
reports/kbs_execution_information_audit.csv and its LaTeX companion. Because several actor inputs
are simulator-global, a strict-local ablation is scientifically warranted. It requires training and
must be prepared as a separate optional command set; no strict-local result may be claimed until run.

## Manuscript implications

- Preserve the geometric-prior conclusion but qualify execution information precisely.
- Add uncertainty to OOD means and explain coupled population/workload changes.
- Do not claim that Distance is cheaper than DeepSets; report control-period utilization instead.
- Do not include confirmatory or top-k numbers until their frozen outputs exist.
- Treat all n=5 selector correlations as descriptive and non-causal.
