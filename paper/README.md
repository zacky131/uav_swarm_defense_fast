# Manual paper build

Run these commands sequentially in the foreground. They do not train or evaluate a policy.

The Stage 3 paper tables and figures use the post-hoc five-seed completion at
`outputs/stage3/five_seed_completion/stage3_primary_statistics.json`. The original frozen matrix
remains unchanged and is retained in the generated source inventory. After entering the repository
in step 1, regenerate and strictly validate all traceable table/figure artifacts before compiling
LaTeX:

```bash
conda run --no-capture-output -n zacks \
  env PYTHONPATH="$PWD/src" \
  python scripts/paper/build_all_paper_artifacts.py \
  --repository-root . --paper-dir paper --manuscript manuscript_rev1.tex --strict
```

1. Enter the repository.

   ```bash
   cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
   ```

2. Check the working tree.

   ```bash
   git status --short
   ```

3. Run the tests.

   ```bash
   PYTHONPATH=src conda run --no-capture-output -n zacks pytest -q
   ```

4. Compile LaTeX once.

   ```bash
   cd paper
   pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
   ```

5. Inspect compilation warnings.

   ```bash
   rg -n "Warning|Overfull|Underfull|undefined" manuscript_rev1.log
   ```

6. Compile the bibliography.

   ```bash
   bibtex manuscript_rev1
   ```

7. Generate the final PDF and return to the repository root.

   ```bash
   pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
   pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
   cd ..
   ```
