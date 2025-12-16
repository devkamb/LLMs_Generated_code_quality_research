#!/usr/bin/env bash
set -euo pipefail

# Always run from the auto_eval root
cd "$(dirname "$0")"

echo "=== Rebuilding everything from scratch ==="

# 0) Clean old artifacts that can confuse things
echo "[0] Cleaning old results / pairs / figures..."
rm -rf results/runs \
       results/all_runs_metrics.csv \
       results/all_runs_metrics.jsonl \
       results/figures \
       data/kernelbench_pytorch_jax_pairs.jsonl

mkdir -p results/runs results/figures data

# 1) Set models
# TRANSLATE_MODEL: used inside translator_gpt41_strict
# EVAL_MODEL: used by ICE evaluator in run_quality.sh
export TRANSLATE_MODEL="gpt-4.1"
export EVAL_MODEL="gpt-4.1-mini"

echo "[1] Running quality pipeline for all KernelBench levels..."

# Level 1: 100 samples
./run_quality.sh level_1 100 gpt41_strict_full_v2

# Level 2: 100 samples
./run_quality.sh level_2 100 gpt41_strict_full_v2

# Level 3: 50 samples
./run_quality.sh level_3 50 gpt41_strict_full_v2

# Level 4: 20 samples
./run_quality.sh level_4 20 gpt41_strict_full_v2

echo "[2] Merging per-file metrics across all runs..."
python src/merge_run_metrics.py \
  --runs_root results/runs \
  --out_csv results/all_runs_metrics.csv \
  --out_jsonl results/all_runs_metrics.jsonl

echo "[3] Building high-quality PyTorch↔JAX paired dataset..."
# Start with a reasonably high AQS threshold.
# If this is too small, you can later re-run just this step with 55 or 50.
python src/build_paired_dataset.py \
  --runs_root results/runs \
  --out_jsonl data/kernelbench_pytorch_jax_pairs.jsonl \
  --aqs_threshold 60 \
  --require_success

echo "[4] Making figures from merged metrics + pairs..."
python src/visualize_results.py \
  --metrics_csv results/all_runs_metrics.csv \
  --pairs_jsonl data/kernelbench_pytorch_jax_pairs.jsonl \
  --outdir results/figures

echo "✅ Rebuild complete."
echo "  - Merged metrics: results/all_runs_metrics.csv / .jsonl"
echo "  - Pairs:          data/kernelbench_pytorch_jax_pairs.jsonl"
echo "  - Figures:        results/figures/"