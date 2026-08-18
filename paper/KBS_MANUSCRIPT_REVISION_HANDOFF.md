# KBS Manuscript Revision — Conversation Handoff

## 1. Purpose of this document

This file summarizes the complete manuscript-revision conversation so the work can continue in a new ChatGPT conversation without reconstructing the project history. The target journal is **Knowledge-Based Systems (KBS)**. The manuscript concerns knowledge-guided graph representations for continuous multi-agent reinforcement learning in multi-UAV defensive counter-air.

The latest working files produced in this conversation are:

- `manuscript_rev1.tex` — revised, compact, method-centered manuscript.
- `cas-refs_rev1.bib` — revised bibliography used by `manuscript_rev1.tex`.
- `KBS_MANUSCRIPT_REVISION_HANDOFF.md` — this handoff document.

The LaTeX source calls:

```latex
\bibliographystyle{cas-model2-names}
\bibliography{cas-refs_rev1}
```

Therefore, `manuscript_rev1.tex` and `cas-refs_rev1.bib` should be placed in the same project directory.

---

## 2. Original material supplied by the author

### Original manuscript files

- `manuscirpt_rev0(1).tex` / later local revision `manuscirpt_rev0(2).tex`
- `manuscirpt_rev0.pdf` / `manuscirpt_rev0(1).pdf`
- `cas-refs.bib` / later local revision `cas-refs(1).bib`
- `KBS_PAPER_FINALIZATION_CONTEXT(1).md`

### Anchor papers used for writing style and journal flow

- `1-s2.0-S0957417425033172-main(1).pdf`
- `1-s2.0-S0952197626019779-main(1).pdf`

### Additional related papers supplied during the conversation

1. `01_Piao_2023_TRISONIC.pdf`
2. `02_Sun_2023_TwoStage_Graph_Attention.pdf`
3. `03_Duan_2025_Latent_Temporal_Sparse_Graph.pdf`
4. `04_Zhang_2025_Influence_Sparse_Graph.pdf`
5. `05_Pang_2025_KBS_Leader_Follower.pdf`
6. `06_Jiang_2023_MultiAgent_Transformer.pdf`
7. `07_Zheng_2024_UAV_Swarm_MARL_Transfer.pdf`
8. `08_Qian_2024_H3E_Expert_Knowledge.pdf`
9. `09_Liles_2023_Air_Battle_Contextual_Decomposition.pdf`
10. `10_Oh_2026_GNN_RL_Weapon_Target_Assignment.pdf`

The KBS leader–follower paper by Pang et al. was especially useful for understanding the expected compactness, story structure, evidence presentation, and reference style of a KBS article.

---

## 3. Main diagnosis of the original manuscript

The original manuscript was technically detailed but read more like an implementation report than a journal article. Its main problems were:

- Approximately 32 pages in the supplied PDF.
- About 21 figures and 22 tables.
- Too much space devoted to field-level audits, implementation provenance, checkpoint hashes, code behavior, complete reward definitions, and per-seed tables.
- The proposed method was not consistently presented as the central research contribution.
- Results were reported in many separate sections without one strong explanatory narrative.
- The distinction between the prespecified experiment and later follow-up experiments needed clearer handling.
- The manuscript sometimes emphasized implementation completeness more than the scientific question.

The recommended KBS-style story was therefore reduced to one central thesis:

> **DRG-MARL uses semantically typed geometric knowledge to restrict the relational information entering a continuous MARL actor, and the relation budget is itself a consequential inductive bias.**

The revision intentionally avoids claiming that graph message passing, distance pruning, or top-k selection is individually new. The contribution is the controlled isolation of:

1. the **source of relational relevance** — geometric, analytical, learned soft attention, or learned hard sparsification; and
2. the **bandwidth of relational information** — how many teammate and attacker relations enter the actor.

---

## 4. Proposed method and scientific positioning

The method is named **DRG-MARL: Distance-Relation Graph Multi-Agent Reinforcement Learning**.

For each defender, the actor:

1. constructs an ego-centric heterogeneous graph;
2. represents ego, teammate, attacker, and mission-context nodes separately;
3. ranks valid teammate and attacker relations independently using geometric distance;
4. retains at most `k` relations from each semantic type;
5. processes the retained relations with separate typed message functions;
6. produces bounded continuous acceleration and turn-rate commands;
7. uses centralized training with a decentralized parameter-shared actor.

The central knowledge-based interpretation is:

- prior geometric knowledge determines **which relations enter the actor**;
- learned message functions determine **how those retained relations affect control**;
- the relation budget determines **how broadly the actor reasons at each step**.

The canonical actor uses local sensing plus mission-service information. It must not be described as communication-free or purely onboard-local. A strict-local ablation removes the mission-service fields.

---

## 5. Experimental chronology that must be preserved

The chronology is scientifically important and must remain explicit.

### Prespecified primary configuration

- `k = 2` was the original prespecified relation budget.
- It was used for the main controlled representation comparison.
- The original methods and checkpoints were frozen before the initial/common evaluation and separately committed 400-scenario evaluation bank.

### Focused post-hoc relation-budget study

- `k = 1`, `k = 4`, and all-valid configurations were trained after the original comparison.
- The original `k = 2` checkpoints were reused.
- The new checkpoints were frozen before their own rollouts on the 400-scenario bank.
- However, that bank had already been accessed for the original comparison.

Required wording:

> The relation-budget result is a frozen-checkpoint evaluation on a precommitted 400-scenario bank, not a second researcher-blind confirmatory experiment.

Do not retroactively describe `k = 1` as the prespecified primary method. Use `k = 2` for the original representation-comparison claims and `k = 1` for the later relational-bandwidth finding.

---

## 6. Main verified numerical results retained in Revision 1

### Curriculum-matched common-test comparison

| Method | Interception mean | Sample SD |
|---|---:|---:|
| Flat + M2 matched | 0.161 | 0.052 |
| DeepSets | 0.459 | 0.191 |
| Distance without derived threat fields | 0.722 | 0.138 |
| Distance Relation, `k = 2` | 0.844 | 0.077 |
| Reachability top-k | 0.546 | 0.394 |
| MAGAT-inspired PPO | 0.576 | 0.353 |
| CASEC-inspired sparse PPO | 0.374 | 0.327 |

Important paired effects:

- Distance minus matched Flat+M2: `0.683`, 95% seed-bootstrap interval `[0.628, 0.736]`.
- Distance minus DeepSets: `0.385`, interval `[0.215, 0.610]`.

### Separately committed 400-scenario bank

| Method | Interception mean | Sample SD |
|---|---:|---:|
| Flat + M2 matched | 0.166 | 0.052 |
| DeepSets | 0.456 | 0.196 |
| Distance without derived threat fields | 0.734 | 0.131 |
| Distance Relation, `k = 2` | 0.849 | 0.075 |
| Reachability top-k | 0.546 | 0.394 |
| MAGAT-inspired PPO | 0.578 | 0.353 |
| CASEC-inspired sparse PPO | 0.375 | 0.321 |

### Relation-budget study

| Budget | Common test mean (SD) | 400-scenario bank mean (SD) |
|---|---:|---:|
| `k = 1` | 0.976 (0.011) | 0.977 (0.008) |
| `k = 2` | 0.844 (0.077) | 0.849 (0.075) |
| `k = 4` | 0.435 (0.300) | 0.437 (0.302) |
| All valid | 0.406 (0.351) | 0.410 (0.344) |

Paired `k = 1 - k = 2` effects:

- Common test: `0.132`, interval `[0.076, 0.200]`.
- 400-scenario bank: `0.129`, interval `[0.073, 0.193]`.

All distance actors have 70,164 actor parameters. The performance change is therefore not caused by network size.

### Actor–critic factorial

| Actor and critic | Interception mean |
|---|---:|
| Flat + M2 | 0.161 |
| Flat + GraphCritic | 0.170 |
| Distance + M2 | 0.844 |
| Distance + GraphCritic | 0.719 |

Factorial effects:

- Distance-actor main effect: `0.616 [0.484, 0.737]`.
- Graph-critic main effect: `-0.058 [-0.239, 0.094]`.
- Actor–critic interaction: `-0.134 [-0.315, 0.009]`.

Only the actor-effect interval excludes zero. The main gain should therefore be attributed to the relational actor representation, not to an independent graph-critic benefit.

### Strict-local execution ablation

| Condition | Bank interception mean (SD) | Perfect defense | Collision contact (s) |
|---|---:|---:|---:|
| Canonical `k = 1` | 0.977 (0.008) | 0.770 | 1.247 |
| Strict-local `k = 1` | 0.968 (0.017) | 0.706 | 1.664 |
| Canonical `k = 2` | 0.849 (0.075) | 0.224 | 1.271 |

Canonical-minus-strict interception difference:

- `0.009`, interval `[-0.0003, 0.0212]`.

Interpretation:

- Five seeds do not establish a reliable mean-interception benefit from mission-service inputs.
- However, safety-related behavior worsens under strict-local execution.
- The canonical model must still be described as decentralized execution with local sensing and mission-service support.

### OOD evidence

- Frozen `k = 1` checkpoints outperform `k = 2` in all eight tested OOD conditions.
- `k = 1` OOD means range from 0.910 to 0.984.
- Paired improvements range from 0.065 to 0.159.
- All eight paired training-seed bootstrap intervals are above zero.

The eight conditions combine population/workload changes and environment shifts. They are bundled stress tests, not a causal scaling law or proof of unrestricted scalability.

### Computational evidence

Approximate synchronized CPU batch-four actor latency:

- DeepSets: 103 microseconds.
- Distance Relation: 418 microseconds.
- MAGAT-inspired PPO: 512 microseconds.
- CASEC-inspired sparse PPO: 598 microseconds.

Within the distance family, `k = 1` and `k = 2` are both approximately 413 microseconds because the current implementation uses padded dense tensors.

Required interpretation:

> Top-k is an information-selection bottleneck, not a demonstrated sparse-compute or runtime advantage.

---

## 7. Revision 1 manuscript structure

`manuscript_rev1.tex` uses the following compact structure:

1. Introduction
2. Related Work
3. Problem Formulation
4. Knowledge-Guided Relation Graph MARL
5. Experimental Design
6. Results
7. Discussion
8. Conclusion

The appendices from the original manuscript were removed from the main paper. Detailed code audits, hashes, full reward tables, complete per-seed tables, and provenance material should be retained separately as supplementary material or repository documentation if needed.

The new Introduction follows a funnel/CARS structure:

1. broad UAV and defensive decision-making context;
2. MARL and relational representation background;
3. prior knowledge versus learned relation selection;
4. unresolved source-versus-bandwidth gap;
5. explicit research questions;
6. contributions and paper map.

Introduction paragraphs contain multiple references, generally 2–5 or more per paragraph, as requested.

---

## 8. References and bibliography status

Validation of `manuscript_rev1.tex` and `cas-refs_rev1.bib` produced:

- **42 unique cited references**.
- **41 cited journal articles**.
- **13 cited Knowledge-Based Systems articles**.
- No missing citation keys.
- The `.bib` file contains additional inherited entries that are not printed unless cited.

The KBS references include work on:

- evolutionary MARL for multi-UAV air combat;
- heterogeneous-graph MARL with limited communication;
- human-attention-guided heterogeneous MARL;
- hierarchical RL from imperfect demonstrations;
- adaptive cooperative policy capacity;
- UAV path planning and exploration;
- UAV observation-sequence transformers;
- explainable deep RL;
- distributed multi-agent deep RL;
- hierarchical leader–follower multi-UAV combat.

The bibliography was checked with BibTeX in a validation build.

---

## 9. Figures and tables retained or expected

### Existing figure paths referenced by Revision 1

Place the following files under the project’s `figs/` directory:

- `figs/system_overview.png`
- `figs/kbs_curriculum_matched_performance.pdf`
- `figs/kbs_topk_sensitivity.pdf`
- `figs/kbs_k1_vs_k2_ood.pdf`

The LaTeX source uses a `\safegraphic` helper. If an image is absent, compilation shows a framed reminder instead of failing. For submission, all figure files must be restored and visually checked.

### Visible author-action placeholders

Revision 1 intentionally contains placeholders for evidence that was not available in the supplied artifacts:

1. **Random-`k = 1` control**
   - Randomly choose one valid teammate and one valid attacker relation per type.
   - Same actor, critic, parameter count, training budget, seeds, and evaluation scenarios.
   - Purpose: distinguish nearest-neighbor geometric knowledge from sparsity alone.

2. **Typed versus untyped/shared message ablation**
   - Keep nearest `k = 1` selection.
   - Replace separate defender–defender and attacker–defender message maps with a shared relation function.
   - Purpose: determine whether semantic typing contributes beyond top-k selection and parameterization.

3. **Same-scenario qualitative trajectory and edge figure**
   - Compare `k = 1`, `k = 2`, and all-valid policies under identical initial conditions.
   - Show defender and attacker trajectories, interception/penetration events, and retained typed edges at representative times.
   - Avoid selecting only an unusually successful episode.

4. **Data and code availability statement**
   - Replace the visible placeholder with repository URL, artifact DOI, access conditions, and evaluation-manifest description before submission.

No numerical results were invented for these missing items.

---

## 10. Validation completed

The final Revision 1 files were checked as follows:

- Every citation key in the LaTeX file exists in the revised bibliography.
- BibTeX completed without errors.
- Cross-references resolved in the validation build.
- No overfull boxes remained in the generic two-column validation.
- A generic A4 two-column proxy compiled to **14 pages**, including references and visible placeholders.
- The exact KBS/CAS page count may shift when compiled using the official `cas-dc.cls` and real figure files.

The validation environment did not contain the Elsevier CAS class, so a temporary standard two-column article wrapper was used only to check syntax, references, layout pressure, and approximate page count. The delivered manuscript itself still uses:

```latex
\documentclass[a4paper,fleqn]{cas-dc}
```

---

## 11. Claims that must not be overstated

Future revisions must preserve the following boundaries:

- Do not call `k = 1` the prespecified primary method.
- Do not describe the relation-budget bank evaluation as a second untouched or researcher-blind confirmation.
- Do not claim distance selection is universally better than learned attention or sparsification.
- Do not claim the canonical actor is communication-free.
- Do not claim formal safety from approximate reachability or threat features.
- Do not claim sparse runtime or memory improvement from logical top-k pruning.
- Do not claim unrestricted scalability from eight bundled OOD tests.
- Do not interpret similar mean interception in the strict-local ablation as equivalent safety.
- Do not invent results for random selection, untyped messages, real-world flight, or missing safety comparisons.

The defensible conclusion is narrower:

> Under the tested PPO/CTDE pipeline and UAV-defense simulator, a stable geometric relevance prior and a tight per-type relation budget improve mission performance and training reproducibility. Both the source and bandwidth of relational information are consequential actor-design choices.

---

## 12. Recommended next work in the new conversation

Proceed in this order:

1. Upload or attach `KBS_MANUSCRIPT_REVISION_HANDOFF.md`, `manuscript_rev1.tex`, and `cas-refs_rev1.bib`.
2. Compile the manuscript in the author’s actual Elsevier CAS project with the real figure directory.
3. Check the exact page count, float placement, table readability, and figure resolution.
4. Review the revised manuscript section by section, beginning with the Abstract and Introduction.
5. Run the random-`k = 1` and untyped-message experiments using the same canonical protocol.
6. Replace only the marked placeholders after verified results are available.
7. Create the qualitative same-scenario trajectory/edge figure from logged trajectories.
8. Add the final data/code availability statement.
9. Perform a final claim–evidence audit before submission.

Suggested opening prompt for the new conversation:

> Continue my Knowledge-Based Systems manuscript using the attached `KBS_MANUSCRIPT_REVISION_HANDOFF.md`, `manuscript_rev1.tex`, and `cas-refs_rev1.bib`. Treat the handoff as the authoritative project history. Preserve the distinction between the prespecified `k = 2` study and the post-hoc `k = 1` relation-budget follow-up. Do not invent missing results. First, review the current Revision 1 manuscript for scientific consistency, claim–evidence alignment, and KBS submission readiness, then tell me the highest-priority corrections before editing any file.

---

## 13. Author preference for future assistance

Keep recommendations bounded and evidence-driven. Avoid repeatedly proposing new experimental stages without explaining exactly which claim each experiment supports. When suggesting an experiment, specify:

- the unresolved claim;
- the minimum control needed;
- expected possible outcomes;
- how each outcome would change the manuscript;
- whether the experiment is essential for submission or optional future work.

The objective is a credible KBS journal paper, not perfect performance or an endless sequence of additional experiments.
