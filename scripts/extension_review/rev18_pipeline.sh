#!/usr/bin/env bash
# rev18 training stages in order (bridges -> 500k finals and bridge-free -> baseline tuning -> 5M).
cd "$(dirname "$0")/../.."
for stage in 02_bridges 03_finals_500k 05_baseline_tuning 04_finals_5m; do
  f=scripts/extension_review/rev18_jobs/$stage.txt
  echo "$(date -Is) START $stage"; scripts/extension_review/rev17_queue.sh "$f" 10
done
echo "$(date -Is) PIPELINE DONE"
