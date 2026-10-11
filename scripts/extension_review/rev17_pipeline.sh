#!/usr/bin/env bash
# Runs rev17 training stages in order after the hyperparameter screen finishes.
cd "$(dirname "$0")/../.."
while pgrep -f "rev17_jobs/01_hparam_screen.txt" > /dev/null; do sleep 30; done
for stage in 02_agg_bridge 03_agg_final 04_hparam_confirm 05_scale_continue; do
  f=scripts/extension_review/rev17_jobs/$stage.txt
  if [ -f "$f" ]; then echo "$(date -Is) START $stage"; scripts/extension_review/rev17_queue.sh "$f" 10; else echo "$(date -Is) SKIP $stage (no job file)"; fi
done
echo "$(date -Is) PIPELINE DONE"
