# Paper Preparation Workflow

This package prepares the journal manuscript from existing frozen artifacts only.

To retrain every network and reproduce the evaluation outputs before building
the paper, follow
[`../README_FULL_REPRODUCTION.md`](../README_FULL_REPRODUCTION.md) instead.

> **DO NOT run training or sealed evaluation while preparing the paper.**
>
> Run every command below sequentially in the foreground. Do not use `nohup`, `tmux`, `screen`, `&`, `disown`, or another background launcher.

Repository: `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast`

Environment: `zacks`

## Step 1 — Enter the repository

Purpose: make every later relative path resolve from the project root.

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
pwd
```

Expected output: the printed path exactly matches the repository path above.

Failure condition: the directory does not exist or `pwd` prints a different path.

Inspect before continuing: confirm that `pyproject.toml`, `outputs/stage3`, `reports`, and `paper` exist.

## Step 2 — Verify Git status and the source tag

Purpose: identify the paper branch and prove that the frozen experiment tag has not moved.

```bash
git status --short
git branch --show-current
git rev-list -n 1 stage3-v0.3.0
git show-ref --tags stage3-v0.3.0
```

Expected output: branch `paper-relation-graph-manuscript`; tag commit `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`; changes limited to `paper/` and `scripts/paper/`.

Failure condition: the tag is absent, resolves elsewhere, or unrelated worktree changes are present.

Inspect before continuing: compare the tag commit with `paper/generated/source_inventory.json` after Step 5.

## Step 3 — Verify the Conda environment

Purpose: confirm the interpreter and locally installed scientific stack.

```bash
conda run -n zacks python --version
conda run -n zacks python -c "import torch, numpy, uav_swarm_defense; print(torch.__version__); print(torch.cuda.is_available()); print(numpy.__version__); print(uav_swarm_defense.__version__)"
```

Expected output: Python imports succeed and print PyTorch, CUDA availability, NumPy, and package versions.

Failure condition: Conda cannot find `zacks` or the package imports fail.

Inspect before continuing: record version differences; do not modify a frozen checkpoint to accommodate them.

## Step 4 — Run repository verification

Purpose: establish that the source tree and paper scripts satisfy the existing checks.

Run these separately and in order:

```bash
conda run -n zacks pytest -q
```

```bash
conda run -n zacks ruff check .
```

```bash
conda run -n zacks ruff format --check .
```

```bash
conda run -n zacks mypy src/uav_swarm_defense
```

Expected output: each command exits successfully; pytest reports no failures, Ruff reports no violations or formatting changes, and MyPy reports success.

Failure condition: any command returns nonzero.

Inspect before continuing: understand a failure before proceeding. Do not retrain or reevaluate to repair a paper-generation failure.

## Step 5 — Audit frozen result files

Purpose: hash the exact raw outputs, resolved configurations, reports, and seed files used for the paper.

```bash
conda run -n zacks python scripts/paper/audit_paper_sources.py \
  --repository-root . \
  --output paper/generated/source_inventory.json \
  --report paper/supplementary/artifact_inventory.md
```

Expected output: JSON reports zero missing required artifacts and writes the inventory and Markdown report.

Failure condition: a required file is missing or the command attempts to import a trainer or evaluator.

Inspect before continuing:

```bash
less paper/supplementary/artifact_inventory.md
```

Confirm that Stage 3 primary statistics, OOD summary, performance files, resolved configurations, and checkpoint hashes are found. Missing optional files must remain visibly missing.

## Step 6 — Generate paper tables

Purpose: create the seven main LaTeX/CSV table pairs and the supplementary per-seed table from frozen data.

```bash
conda run -n zacks python scripts/paper/build_paper_tables.py \
  --source-inventory paper/generated/source_inventory.json \
  --output-dir paper/tables \
  --numbers-json paper/generated/paper_numbers.json \
  --numbers-csv paper/generated/paper_numbers.csv \
  --manifest paper/generated/source_manifest.json
```

Expected output: seven main tables, one supplementary table, and machine-readable numbers and provenance.

Failure condition: a raw key is absent, a JSON/YAML file cannot be read, or generation exits nonzero.

Inspect before continuing:

```bash
ls -1 paper/tables
less paper/tables/primary_results.csv
less paper/tables/safety_results.csv
```

Check method names, seed counts, confidence intervals, heuristic rows, and unavailable fields.

## Step 7 — Generate paper figures

Purpose: render the three method/protocol diagrams and six result figures in PDF and PNG.

```bash
conda run -n zacks python scripts/paper/build_paper_figures.py \
  --numbers paper/generated/paper_numbers.json \
  --source-manifest paper/generated/source_manifest.json \
  --output-dir paper/figures
```

Expected output: nine figure names, each with `.pdf` and `.png`, and appended figure provenance.

Failure condition: a required paper-number key is absent, plotting fails, or either format is missing.

Inspect before continuing:

```bash
find paper/figures -maxdepth 1 -type f | sort
```

Open the PNG files and check labels, clipping, seed points, OOD ordering, and the explicit negative result.

## Step 8 — Validate every reported number

Purpose: compare manuscript claim keys and table numbers with the generated number bundle, source manifest, hashes, seed labels, and confidence-interval rules.

```bash
conda run -n zacks python scripts/paper/validate_paper_numbers.py \
  --manuscript paper/manuscript.tex \
  --numbers paper/generated/paper_numbers.json \
  --manifest paper/generated/source_manifest.json \
  --output paper/generated/validation_report.md \
  --strict
```

Expected output: status `PASS`, zero numeric errors, and bibliography TODOs listed as warnings.

Failure condition: status `FAIL`, missing source/hash, unmatched table value, missing figure, reversed interval, inconsistent method name, or incorrect seed label.

Inspect before continuing:

```bash
less paper/generated/validation_report.md
```

Resolve numeric errors before compilation. Bibliography TODOs may remain only when clearly disclosed.

## Step 9 — Rebuild all lightweight artifacts

Purpose: prove that the complete read-only aggregation pipeline succeeds in one sequential foreground command.

```bash
conda run -n zacks python scripts/paper/build_all_paper_artifacts.py \
  --repository-root . \
  --paper-dir paper \
  --strict
```

Expected output: audit, table, figure, and validation summaries followed by confirmation that no training/evaluation was launched.

Failure condition: any child command exits nonzero.

Inspect before continuing: verify that no run directory, checkpoint, sealed CSV, or OOD JSON has a new modification time.

## Step 10 — Compile LaTeX

Purpose: produce the manuscript PDF without changing experiment artifacts.

Preferred command:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
cd ..
```

Fallback when `latexmk` is unavailable:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
cd ..
```

Expected output: `paper/manuscript.pdf`.

Failure condition: LaTeX reports a fatal error, missing input, or missing figure.

Inspect before continuing: review the log for undefined references and overfull boxes, then visually inspect every table and figure.

## Step 11 — Inspect the PDF and final report

Purpose: perform the final human-readable reproducibility check.

```bash
ls -lh paper/manuscript.pdf
pdfinfo paper/manuscript.pdf
less paper/generated/validation_report.md
git status --short
```

Expected output: a nonempty manuscript PDF, validation status `PASS`, and worktree changes limited to paper assets, paper scripts, and documentation.

Failure condition: the PDF is missing/corrupt, validation fails, or unrelated paths changed.

Inspect before continuing: title and abstract numbers; contribution count; table readability; figure labels; confidence intervals; seed counts; mission--safety language; limitations; and every `TODO_REFERENCE_*`.

## Prohibited commands

Do not run training entry points, fine-tuning scripts, checkpoint search, or any `evaluate_*` command with sealed/OOD seeds. Do not use a command ending in `&`, and do not use `nohup`, `tmux`, `screen`, or `disown`. Missing experiments belong in Limitations or Missing Optional Analysis, never in an automatic queue.
