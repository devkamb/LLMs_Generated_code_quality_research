#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_quality.sh level_1 50 gpt41_strict_run
#   ./run_quality.sh level_2 25 mytag

LEVEL="${1:-level_1}"        # level_1 | level_2 | level_3 | level_4
LIMIT="${2:-25}"             # how many samples
PROMPT_TAG="${3:-strict}"    # just used in naming the run directory

AE_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$AE_DIR/src"
DATA="$AE_DIR/data"
RES="$AE_DIR/results"

echo "=== AutoEval run ==="
echo "LEVEL      = $LEVEL"
echo "LIMIT      = $LIMIT"
echo "PROMPT_TAG = $PROMPT_TAG"

# 0) clean old sample dirs for a fresh run slice
echo "[0] Cleaning old samples and outputs..."
rm -rf "$DATA/pytorch_samples" "$DATA/jax_outputs"
mkdir -p "$DATA/pytorch_samples" "$DATA/jax_outputs" "$RES"

# 1) harvest
echo "[1] Harvesting KernelBench ($LEVEL, limit=$LIMIT)..."
python "$SRC/collect_results.py" harvest \
  --split "$LEVEL" \
  --limit "$LIMIT" \
  --out_dir "$DATA/pytorch_samples"

# 2) translate with strict translator
echo "[2] Translating PyTorch → JAX with strict translator..."
python "$SRC/collect_results.py" translate \
  --in_dir "$DATA/pytorch_samples" \
  --out_dir "$DATA/jax_outputs"

# 3) run JAX files
echo "[3] Running JAX files..."
RUN_JSON="$RES/run_results.json"
python "$SRC/collect_results.py" run \
  --folder "$DATA/jax_outputs" \
  --out "$RUN_JSON"

# 4) structure analysis
echo "[4] Computing structure scores..."
STRUCT_JSON="$RES/structure_scores.json"
python "$SRC/structure_analyzer.py" \
  --folder "$DATA/jax_outputs" \
  --out "$STRUCT_JSON"

# 5) metrics / summary
TS_DIR="$RES/runs/$(date +"%Y-%m-%d-%Hh%M")_${LEVEL}_${PROMPT_TAG}_n${LIMIT}"
mkdir -p "$TS_DIR"
cp "$RUN_JSON" "$TS_DIR/run_results.json"
cp "$STRUCT_JSON" "$TS_DIR/structure_scores.json"

echo "[5] Aggregating metrics..."
python "$SRC/evaluate_metrics.py" \
  --run_results "$TS_DIR/run_results.json" \
  --structure_json "$TS_DIR/structure_scores.json" \
  --outdir "$TS_DIR"

echo "✅ Done. Run directory: $TS_DIR"