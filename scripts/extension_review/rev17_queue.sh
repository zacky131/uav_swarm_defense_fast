#!/usr/bin/env bash
# Usage: rev17_queue.sh JOBFILE PARALLEL  -- runs job lines with a bounded worker pool.
cd "$(dirname "$0")/../.."
grep -v '^\s*#' "$1" | grep -v '^\s*$' | xargs -P "$2" -L 1 scripts/extension_review/rev17_run_job.sh
echo "QUEUE DONE $1"
