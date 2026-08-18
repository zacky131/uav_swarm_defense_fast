# Stage 3 source discrepancy report

The manuscript uses frozen raw results and manifests before reports, following the requested source priority.

## Recorded differences

1. The annotated tag object for `stage3-v0.3.0` has object ID `7a2dcd6de700fe846f64b1378c79d80e3dd602f6`; peeling the tag resolves to the requested Stage 3 commit `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`. This is normal annotated-tag structure, not a moved tag.
2. Final distance-run manifests record training-source commit `7098e9b106bc5c64d068d9e9e21e55246656eed1`, whereas the Stage 3 release tag resolves to `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`. The manuscript reports both: the first identifies the code recorded when the runs were created, and the second identifies the frozen Stage 3 release.
3. `reports/zacks_environment_snapshot.txt` contains stale editable-package metadata showing version `0.1.0`, while the five Stage 3 run manifests and Stage 3 preflight report record package version `0.3.0`. The manuscript uses `0.3.0`, because run manifests have higher source priority and describe the frozen experiments directly.
4. Two report/table displays differ only at half-way decimal rounding: exact OOD values are `0.3075` for dynamics/waves Hungarian and `0.8055` for robustness distance relation. Some prose rounds these to `0.308` and `0.806`, while generated tables use `0.307` and `0.805`. The underlying raw values agree; this is not a result-data disagreement.

No disagreement was found between the frozen primary raw statistics and the main five-seed mission or safety values used in the manuscript.
