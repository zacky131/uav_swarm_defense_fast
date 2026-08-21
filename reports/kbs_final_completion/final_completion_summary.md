# KBS final-completion summary

## Repository and protocol

- Branch: `kbs-final-reachability-and-validation`
- Historical-artifact baseline commit: `8b1a2a4ced2c1b8cd2a4890928d23f8938db96cd`
- Historical integrity audit: PASS; all 28 frozen artifacts match their recorded SHA-256 digests.
- Reachability protocol freeze commit: `5cdb482`.
- Reachability selected-checkpoint freeze commit: `c1ddeeb`.
- Prospective-bank manifest commit: `0e035b224a0fe7f1b0100381b387b404dd8d72ed`.
- Prospective-bank pre-access seal commit: `7e8f77a`.
- Final result-generation commit before manuscript handoff: `60d4db5`.
- All training and evaluation jobs were run sequentially in the foreground. No detached or background process was used.
- No frozen historical result or canonical checkpoint was overwritten, and no tuning, retraining, or checkpoint reselection occurred after evaluation access.

## Reachability k=1

The configuration is `configs/kbs/reachability_k1.yaml`. The definition and freeze records are
`reachability_k1_definition.md`, `reachability_k1_freeze.md`, and
`reachability_k1_freeze.json` in this directory. The condition is the historical
Reachability top-2 implementation with only `graph_top_k: 2 -> 1`. Consequently, the
analytical attacker score and all actor/critic, PPO, curriculum, reward, and validation
settings are unchanged. Historical teammate semantics are also unchanged: all valid DD
edges are retained, so this control matches attacker-channel bandwidth but is not a fully
degree-matched DD/AD comparison with canonical nearest k=1.

All five checkpoints were selected using validation only and frozen before common-test or
400-bank access. The actor has 70,420 parameters and the critic has 48,513 parameters.

| Training seed | Selected step | Common interception | 400-bank interception |
|---:|---:|---:|---:|
| 0 | 500,000 | 0.864167 | 0.867292 |
| 1 | 350,208 | 0.950833 | 0.966042 |
| 2 | 401,408 | 0.944167 | 0.955833 |
| 3 | 500,000 | 0.965000 | 0.966875 |
| 4 | 450,560 | 0.955833 | 0.966250 |

Reachability k=1 is 0.936000 (sample SD 0.040869) on the common test and 0.944458
(0.043380) on the frozen precommitted 400-scenario bank. Canonical nearest k=1 is
0.976167 (0.010811) and 0.977292 (0.007513), respectively. Canonical-minus-Reachability
paired effects are 0.040167 (10,000-resample seed-bootstrap 95% percentile CI
[0.011333, 0.083500]) on common test and 0.032833 [0.005542, 0.074833] on the 400 bank.

Interpretation: under the tested DCA dynamics, nearest local geometry is a more effective
same-attacker-bandwidth relevance prior than the implemented analytical score. This is a
task-conditional result, not evidence of universal nearest-neighbor optimality; the retained
all-valid DD semantics are an explicit limitation.

## Prospective untouched 500-scenario bank

- Manifest: `configs/kbs/final_untouched_bank_500.json`
- Seeds: 4,200,000--4,200,499 (500 scenarios)
- Manifest SHA-256: `5d0235d20c5d2fd3d054b101e0bcc2d9218a429d46a3832e5e71d92b9f5615b0`
- Seed-overlap audit: PASS; zero overlap with known training, validation, common-test,
  400-bank, OOD, and qualitative seeds.
- The manifest and 25 learned-policy checkpoints were frozen and committed before first
  policy access. No policy had prior access to these scenarios, and there was no post-access
  tuning, retraining, or reselection.

| Method | Interception mean (sample SD) |
|---|---:|
| Canonical nearest k=1 | 0.976500 (0.009127) |
| Original prespecified k=2 | 0.845367 (0.070034) |
| Random k=1 | 0.209967 (0.203899) |
| Shared-message k=1 | 0.978333 (0.002577) |
| Reachability k=1 | 0.943700 (0.041745) |

Paired canonical-nearest-minus-comparator effects, using training seed as the inferential
replicate and 10,000 percentile-bootstrap resamples, are:

| Comparator | Mean paired effect | 95% CI |
|---|---:|---:|
| Original prespecified k=2 | 0.131133 | [0.082067, 0.184500] |
| Random k=1 | 0.766533 | [0.589000, 0.870633] |
| Shared-message k=1 | -0.001833 | [-0.010667, 0.007000] |
| Reachability k=1 | 0.032800 | [0.005600, 0.074867] |

The prospective holdout confirms the gaps to the original, random, and implemented
Reachability controls. It does not distinguish canonical nearest from Shared-message k=1.

## Knowledge-validity diagnostics

Frozen canonical-nearest and Random-k1 actors were replayed on the existing common
100-scenario set with exact actor-input masks reconstructed before each action. Logging did
not change policy behavior. Values are descriptive rather than causal.

| Diagnostic | Canonical nearest k=1 | Random k=1 |
|---|---:|---:|
| Mean selected-attacker edge duration | 2.584 s | 0.382 s |
| Median selected-attacker edge duration | 2.2 s | 0.2 s |
| Switches per 100 defender control steps | 3.481 | 42.414 |
| Captured target selected at t-1 | 0.993 | 0.440 |
| Captured target selected within preceding 0.5 s | 0.994 | 0.762 |
| Captured target selected within preceding 1.0 s | 0.994 | 0.895 |
| Selected attacker is TTP rank 1 | 0.719 | 0.492 |
| Selected attacker is reachability-margin rank 1 | 0.740 | 0.491 |

## Figure 5 and notebook

- Notebook: `manuscript_rev3_results.ipynb`
- Exact qualitative scenario: seed 6250
- Frozen checkpoint training seed: 0
- Methods and preserved outcomes: canonical k=1 (12/12), original k=2 (10/12), and
  all-valid (10/12).
- Outputs: `paper/figs/kbs_same_scenario_relational_edges.pdf` and `.png`.
- The figure is a 3 x 4 full-episode/snapshot layout. The same frozen episode was retained;
  no new scenario was visually selected.
- Full notebook Run All: PASS (19/19 code cells), including artifact-backed assertions for
  manuscript results and all five-seed primary conditions.

## Manuscripts

- Main source/PDF: `paper/manuscript_rev4.tex`, `paper/manuscript_rev4.pdf` (13 pages).
- Supplement source/PDF: `paper/supplementary.tex`, `paper/supplementary.pdf` (17 pages).
- All locally resolvable red placeholders have been filled. The only remaining red author
  action is the nonlocal public repository URL or archival DOI; none was invented.
- Both documents compile with `latexmk -pdf -interaction=nonstopmode -halt-on-error`.
- No undefined citations or references remain. The main log retains the Elsevier `cas-dc`
  `\\maketitle` overfull-box/empty-anchor class warning. Supplement warnings only report
  LaTeX changing `[h]` float placement to `[ht]`.

## Quality checks

- `pytest -q`: PASS, 326 tests.
- `ruff check .`: PASS.
- `ruff format --check .`: PASS, 517 files formatted.
- `mypy src scripts/kbs --ignore-missing-imports`: PASS, 256 source files.
- Historical digest audit: PASS, 28/28 artifacts.
- Final-bank overlap audit: PASS, zero overlap.
- Main and supplementary LaTeX compilation: PASS.

The scientific chronology remains explicit throughout: k=2 is the original prespecified
configuration; k=1 and mechanism controls are follow-ups; the 400-scenario bank is described
as frozen-checkpoint evaluation on the precommitted bank; and only the newly sealed
500-scenario bank is called the prospective untouched holdout.
