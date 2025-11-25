#!/usr/bin/env bash
set -euo pipefail

# inside auto_eval/
RUN_DIR="$(readlink results/latest || echo results/latest)"
echo "Using run dir: $RUN_DIR"

python src/build_reference_dataset.py \
  --run_dir "$RUN_DIR" \
  --out results/reference_level_2_baseline_n25_trusted.jsonl \
  --min_struct 0.90