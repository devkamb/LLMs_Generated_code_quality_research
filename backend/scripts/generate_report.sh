#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CSV="${1:-$ROOT/results.csv}"
OUT="${2:-$ROOT/backend/report/report.html}"

echo "[1/1] Generating HTML report from ${CSV}"
python -m src.reporting.html_report --csv "${CSV}" --out "${OUT}"
echo "Report written to ${OUT}"
