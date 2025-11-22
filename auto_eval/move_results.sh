#!/usr/bin/env bash
set -euo pipefail

# Usage: bash auto_eval/move_results.sh "2025-11-09-23h00_l1_baseline"
TAG="${1:-$(date +'%Y-%m-%d-%Hh%M')}"
DEST="auto_eval/results/runs/$TAG"
mkdir -p "$DEST"

# Move single-run artifacts (ignore missing)
for f in \
  run_results*.json \
  *_box.png *_hist.png *_ecdf.png \
  error_types.png runtime_vs_size.png \
  status_counts.png success_by_group.png \
  summary.txt auto_refine_summary*.json
do
  [ -e "auto_eval/results/$f" ] && mv -f "auto_eval/results/$f" "$DEST"/
done

# Move comparison artifacts (if exist)
for f in compare_*.png compare_deltas.csv compare_success.txt; do
  [ -e "auto_eval/results/$f" ] && mv -f "auto_eval/results/$f" "$DEST"/
done

# Move fixes if AutoRefine was run
if [ -d auto_eval/results/fixes ]; then
  mkdir -p "$DEST/fixes"
  find auto_eval/results/fixes -maxdepth 1 -name "*.py" -exec mv -f {} "$DEST/fixes/" \;
  rmdir auto_eval/results/fixes 2>/dev/null || true
fi

# Refresh 'latest' symlink so the newest run is easy to open
ln -sfn "$DEST" auto_eval/results/latest

echo "✅ Results archived to $DEST"
