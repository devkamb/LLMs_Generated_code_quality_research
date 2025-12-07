#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_quality.sh level_1 50 gpt41_strict_full
#   ./run_quality.sh level_2 100 gpt41_strict_full
#
# Env:
#   TRANSLATE_MODEL=gpt-4.1 (or whatever)
#   EVAL_MODEL=gpt-4.1-mini (optional, for ICE eval)

LEVEL="${1:-level_1}"        # level_1 | level_2 | level_3 | level_4
LIMIT="${2:-25}"             # number of samples
PROMPT_TAG="${3:-strict}"    # used in run directory name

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

# 1) harvest a slice of KernelBench
echo "[1] Harvesting KernelBench ($LEVEL, limit=$LIMIT)..."
python "$SRC/collect_results.py" harvest \
  --split "$LEVEL" \
  --limit "$LIMIT" \
  --out_dir "$DATA/pytorch_samples"

# 2) translate with strict translator (OpenAI-based)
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

# 5) create timestamped run dir and snapshot all artifacts
TS_DIR="$RES/runs/$(date +"%Y-%m-%d-%Hh%M")_${LEVEL}_${PROMPT_TAG}_n${LIMIT}"
mkdir -p "$TS_DIR"

cp "$RUN_JSON"      "$TS_DIR/run_results.json"
cp "$STRUCT_JSON"   "$TS_DIR/structure_scores.json"

# copy the exact slice of code used for this run
mkdir -p "$TS_DIR/pytorch_samples" "$TS_DIR/jax_outputs"
cp "$DATA/pytorch_samples/"*.py "$TS_DIR/pytorch_samples/" || true
cp "$DATA/jax_outputs/"*.py     "$TS_DIR/jax_outputs/"     || true

# 6) optional ICE-style LLM evaluation (usefulness / correctness)
ICE_JSON=""
if [[ -n "${EVAL_MODEL:-}" && -f "$SRC/llm_ice_evaluator.py" ]]; then
  echo "[5] Running ICE-style LLM evaluation with $EVAL_MODEL..."
  ICE_JSON="$TS_DIR/ice_scores.json"
  python "$SRC/llm_ice_evaluator.py" \
    --pytorch_dir "$TS_DIR/pytorch_samples" \
    --jax_dir "$TS_DIR/jax_outputs" \
    --run_results "$TS_DIR/run_results.json" \
    --out "$ICE_JSON"
else
  echo "[5] Skipping ICE eval (EVAL_MODEL not set or llm_ice_evaluator.py missing)."
fi

# 7) aggregate metrics (runtime + structure + optional ICE)
echo "[6] Aggregating metrics..."
if [[ -n "$ICE_JSON" && -f "$ICE_JSON" ]]; then
  python "$SRC/evaluate_metrics.py" \
    --run_results "$TS_DIR/run_results.json" \
    --structure_json "$TS_DIR/structure_scores.json" \
    --ice_json "$ICE_JSON" \
    --outdir "$TS_DIR"
else
  python "$SRC/evaluate_metrics.py" \
    --run_results "$TS_DIR/run_results.json" \
    --structure_json "$TS_DIR/structure_scores.json" \
    --outdir "$TS_DIR"
fi

echo "✅ Done. Run directory: $TS_DIR"