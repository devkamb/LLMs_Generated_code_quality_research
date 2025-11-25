#!/usr/bin/env bash
set -euo pipefail
export TRANSLATE_MODEL=${TRANSLATE_MODEL:-gpt-4o-mini}

# 1) harvest (tiny slice) + translate
python auto_eval/src/collect_results.py harvest --limit 50 --split level_1
python auto_eval/src/collect_results.py translate --in auto_eval/data/pytorch_samples --out auto_eval/data/jax_outputs

# 2) baseline run + plots
python auto_eval/src/collect_results.py run --folder auto_eval/data/jax_outputs --out auto_eval/results/run_results.json
python auto_eval/src/visualize_results.py --file auto_eval/results/run_results.json

# 3) autorefine + re-run + compare
python auto_eval/src/autorefine.py --mode all --in auto_eval/data/jax_outputs --out auto_eval/results/fixes --summary auto_eval/results/auto_refine_summary.json
python auto_eval/src/collect_results.py run --folder auto_eval/results/fixes --out auto_eval/results/run_results_fixed.json
python auto_eval/src/visualize_results.py --compare auto_eval/results/run_results.json auto_eval/results/run_results_fixed.json