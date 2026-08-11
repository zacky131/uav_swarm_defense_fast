# KBS untouched confirmatory protocol

Status: frozen before first evaluation.

## Access rule

The manifest was created after all methods, selected checkpoints, hyperparameters, observation
schemas, reward weights, and checkpoint-selection rules were frozen. It must never be used for
training, validation, checkpoint selection, architecture development, or hyperparameter tuning.
Every frozen method is evaluated exactly once per scenario. Results may change the interpretation
and manuscript, but no method may be modified after access.

## Frozen files

- branch: kbs-final-strengthening
- repository base commit before manifest commit:
  fa51463ccda33c468f8dc3c72bcc5b417ca07fb9
- scenario manifest: configs/evaluation/kbs_confirmatory_test_seeds.json
- scenarios: 400
- seed range: 910000 through 910399 inclusive
- manifest SHA-256: 2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0
- primary environment: configs/stage2/fixed_team_multi_wave.yaml
- environment SHA-256: a92ec9ea813152be0bca7e556ead34dc78c09289dc184ff72996cbeebc421d16
- canonical protocol: configs/kbs_canonical_protocol.yaml
- canonical-protocol SHA-256 at freeze:
  d1756c2d4e61c3d76c6eb69584ce70b5ec707e57d799eb14890caafd439b212d

## Disjointness audit

Before freezing, every integer in configs/**/*.json and every episode_seed in outputs/**/*.csv was
collected. The existing seed set contained 1,999 distinct values with maximum 9,499. The new
910000--910399 range had zero overlap. This proves repository-level non-reuse; it cannot prove that
an external, unrecorded experiment never used the same integer seeds.

## Evaluation and statistics

- task: unchanged primary 4-defender/12-attacker fixed-team multi-wave scenario
- horizon and scenario generation: unchanged primary environment
- learned-policy replicates: training seeds 0--4
- episodes per selected checkpoint: 400
- within-checkpoint aggregation: mean over scenarios
- across-checkpoint summary: mean, sample SD, median, IQR, and 10,000-resample percentile interval
- paired scenario comparisons: descriptive support only
- independent replicate for learned-policy inference: training seed
- scripted Hungarian comparator: one deterministic rollout per scenario

## Frozen methods

The exact 35 checkpoint and seven configuration hashes are recorded in
reports/kbs_final_method_freeze.json. The scripted comparator is the repository assignment policy.

## Required pre-access check

scripts.kbs.evaluate_confirmatory must verify this manifest hash and refuse execution unless the
manifest is tracked by Git. No confirmatory evaluation has been launched while this report is being
created.
