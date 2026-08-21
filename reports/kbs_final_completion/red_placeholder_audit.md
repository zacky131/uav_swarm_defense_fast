# Red-placeholder audit

Audit date: 2026-08-21  
Source files: `paper/manuscript_rev4.tex`, `paper/supplementary.tex`  
Branch: `kbs-final-reachability-and-validation`

Classification key:

- **A** — can be filled from existing code/configuration
- **B** — can be filled from existing result artifacts
- **C** — requires evaluation-only replay or analysis of frozen replay logs
- **D** — requires Reachability-`k=1` training
- **E** — requires the untouched final-bank evaluation
- **F** — cannot be resolved locally

Macro definitions are not scientific placeholders and are excluded from the item count.

## Main manuscript

| Location | Placeholder | Class | Planned evidence |
|---|---|---:|---|
| `manuscript_rev4.tex:329` | Reachability-`k=1` same-bandwidth control | D | Five frozen training seeds followed by common-test and 400-bank evaluation |
| `manuscript_rev4.tex:331` | Prospective untouched final bank | E | Frozen 500-scenario manifest and one evaluation of each included method |
| `manuscript_rev4.tex:512` | Reachability result and paired inference | D | Generated seed table and paired seed-bootstrap statistics |
| `manuscript_rev4.tex:514` | Untouched-bank result | E | Generated final-bank table and paired statistics |
| `manuscript_rev4.tex:525` | Figure 5 redesign | C | Existing frozen scenario-6250 trace JSON; no new policy training |
| `manuscript_rev4.tex:537` | Knowledge-validity diagnostics | C | Evaluation-only edge/event logging for frozen policies, or complete existing logs if sufficient |
| `manuscript_rev4.tex:563` | Public repository/archive URL or DOI | F | Author must supply a public persistent identifier; local versions and hashes can be filled |

## Supplementary manuscript

| Location | Placeholder | Class | Planned evidence |
|---|---|---:|---|
| `supplementary.tex:65` | Jitter, wave timing, spawn separation, reactive repulsion | A | Environment implementation and frozen YAML |
| `supplementary.tex:79` | Energy update and initial energy | A | Dynamics implementation/default configuration |
| `supplementary.tex:85` | Exact attacker update equations | A | Environment dynamics/guidance implementation |
| `supplementary.tex:115` | Field-by-field observation audit | A | Observation builder and strict-local masking code |
| `supplementary.tex:160` | Checkpoint-feasibility denominators | A | Evaluator metric definitions and checkpoint selector |
| `supplementary.tex:189` | Architecture dimensions and parameter counts | A/B | Model source plus frozen checkpoint state dictionaries |
| `supplementary.tex:199` | Floating-point tie breaking and deterministic test | A | Selector implementation and test suite |
| `supplementary.tex:238` | Bridge configuration and phase-transfer behavior | A | Bridge/final YAML and transfer-training code |
| `supplementary.tex:244` | Checkpoint ranking/fallback pseudocode | A | Checkpoint-selection implementation |
| `supplementary.tex:264` | Validation manifest path/hash | A | Existing manifest and SHA-256 |
| `supplementary.tex:265` | Common-test manifest path/hash | A/B | Existing manifest and source inventory |
| `supplementary.tex:266` | 400-bank path/hash/chronology | A/B | Existing manifest, Git history, and source inventory |
| `supplementary.tex:267` | OOD manifest paths/hashes | A/B | Existing OOD configs/manifests |
| `supplementary.tex:268` | Untouched-bank size/path/hash | E | New frozen 500-scenario manifest |
| `supplementary.tex:273` | Commit IDs and artifact digests | A/B/D/E | Existing and newly generated provenance records |
| `supplementary.tex:297--304` | Exact eight OOD configurations | A | Existing OOD YAML files |
| `supplementary.tex:317` | Seed-level representation results | B | Existing per-episode CSVs |
| `supplementary.tex:321` | Seed-level relation-budget results | B | Existing top-`k` per-episode CSVs |
| `supplementary.tex:325` | Actor--critic factorial | B | Existing generated factorial table/report |
| `supplementary.tex:343` | Canonical/strict-local safety values | B | Existing strict-local safety CSV |
| `supplementary.tex:362` | Random/shared seed values, hashes, paired effects | B | Existing mechanism-control artifacts/checkpoints |
| `supplementary.tex:389` | OOD seed-level values | B | Existing OOD CSV/report; strict-local OOD only if a raw artifact exists |
| `supplementary.tex:403` | Statistical implementation details | A | Statistics scripts and package versions |
| `supplementary.tex:409` | Benchmark protocol and hardware/software | A/B | Benchmark script/results and local system inventory |
| `supplementary.tex:424` | Knowledge-validity diagnostics | C | Frozen replay analysis |
| `supplementary.tex:454` | Reachability-`k=1` means | D | New five-seed evaluations |
| `supplementary.tex:459` | Nearest-minus-Reachability inference | D | New paired seed-bootstrap result |
| `supplementary.tex:484--487` | Four existing methods on untouched bank | E | One frozen final-bank evaluation |
| `supplementary.tex:488` | Reachability on untouched bank | D/E | Frozen Reachability checkpoints evaluated with the other methods |
| `supplementary.tex:493` | Untouched-bank provenance/no-tuning statement | E | Freeze record, manifest hash, evaluation timestamp |
| `supplementary.tex:499` | Qualitative scenario/checkpoint provenance | A/B | Existing selection report, trace JSON, and checkpoint hashes |
| `supplementary.tex:515` | Public repository URL/archive DOI | F | Author-supplied public identifier only |
| `supplementary.tex:515--530` | Local commit/config/manifest/checkpoint/result/version/hardware fields | A/B/D/E | Local files and generated provenance; only the public URL remains F |

## Resolution policy

No value will be inferred from manuscript prose alone when source code, a configuration, or a result artifact is required. Class F remains explicitly marked for author action. Classes D and E will be filled only after their freeze and execution conditions have been satisfied. Historical canonical, `k=2`, OOD, strict-local, Random-`k=1`, Shared-message-`k=1`, and relation-budget artifacts will not be overwritten or reselected.

## Completion update (2026-08-22)

Classes A--E are resolved from verified code, configuration, frozen checkpoints,
evaluation replays, and generated result artifacts. The completed evidence is
recorded in the Reachability-k1, prospective final-bank, knowledge-validity,
Figure 5, and artifact-provenance reports under this directory. The manuscripts
contain no remaining experiment, data, analysis, or result placeholder. The
sole unresolved class-F item is the author-supplied public repository URL or
archival DOI; it remains explicitly red in both manuscripts and no identifier
was invented.
