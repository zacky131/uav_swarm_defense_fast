# Final two KBS issues: repository audit

- Branch: `kbs-final-two-issues`
- Source commit at audit: `2e23ab8d661eb77d543045ad805174759e0f4c17`
- Working tree clean: `no`

## Verified reusable evidence

- Canonical k=1 final checkpoints complete for seeds 0--4: `True`.
- Common result exists at `outputs/kbs_final_strengthening/topk_common/paired_episode_metrics.csv`.
- Precommitted-bank result exists at `outputs/kbs_final_strengthening/topk_confirmatory/paired_episode_metrics.csv`.
- Exact OOD seed manifest: `configs/evaluation/stage3_ood_test_seeds.json` (`d5109ad984749ffec8706aee14ad702460b35e78ab0b83fdf2d6050bb36c0255`).
- Existing k=2, MAGAT, CASEC, and Reachability Top-k OOD rows are reused for statistics; they are not reevaluated.

## Work still requiring manual long execution

- k=1 OOD units already present: `0/40`; absent units require evaluation only.
- Strict-local final checkpoints complete: `0/5`; missing seeds require the frozen two-phase training.
- Strict-local common, 400-scenario, and OOD evaluations require the five selected strict-local checkpoints.

## Verified strict-local semantics

- `ObservationBuilder` zeros assignment-active, role, same-target, communication-link, group-ID, spawn-progress, interception-progress, and penetration-progress fields.
- Communication-only teammate visibility is removed; range-visible teammate state remains.
- Ego state, locally visible entity geometry, masks, locally computed threat quantities, nearest-line distance, sensed attacker count, and mission clock remain.
- Tensor dimensions are unchanged and the centralized critic is unchanged during CTDE training.
- The canonical and strict environment configs resolve identically after changing only `strict_local_actor` back to false.

## Methodological constraints

- k=1 OOD uses the existing 100-seed Stage 3 OOD manifest for every condition.
- Strict-local uses validation only for checkpoint selection; common, precommitted-bank, and OOD results cannot trigger retraining or tuning.
- The 400-scenario bank is precommitted but already accessed, so strict-local evaluation on it is not newly researcher-blind.
- Training seed, not episode, is the inferential replicate.
- Manuscript claims cannot be updated until the corresponding output matrices are complete.
