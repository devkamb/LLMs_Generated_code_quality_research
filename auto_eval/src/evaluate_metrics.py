# src/evaluate_metrics.py

import json
import argparse
from pathlib import Path
from collections import Counter
from typing import Dict, Any, List, Tuple

import math
import csv


def load_json(path: Path):
    return json.loads(path.read_text())


def normalize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {}
    vmin = min(values)
    vmax = max(values)
    if math.isclose(vmin, vmax):
        return {str(i): 0.5 for i in range(len(values))}
    return {
        str(i): (v - vmin) / (vmax - vmin)
        for i, v in enumerate(values)
    }


def compute_metrics(
    run_results: List[Dict[str, Any]],
    struct_scores: Dict[str, float],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Build per-file metrics and global summary.
    """
    per_file: List[Dict[str, Any]] = []

    runtimes = [r.get("runtime", 0.0) for r in run_results if isinstance(r.get("runtime", None), (int, float))]
    rt_norm_map = normalize(runtimes)

    for idx, rec in enumerate(run_results):
        fname = rec["file"]
        status = rec.get("status", "error")
        runtime = float(rec.get("runtime", 0.0) or 0.0)
        error_text = rec.get("error", "") or ""

        success = 1.0 if status == "success" else 0.0
        struct = float(struct_scores.get(fname, 0.0))

        # Rough normalized runtime: fast=1, slow=0
        rt_norm_raw = rt_norm_map.get(str(idx), 0.5)
        rt_norm = 1.0 - rt_norm_raw

        # Very simple error type extraction
        err_type = "none"
        if status != "success":
            first_line = error_text.splitlines()[0].strip() if error_text else ""
            if ":" in first_line:
                err_type = first_line.split(":", 1)[0]
            elif first_line:
                err_type = first_line
            else:
                err_type = status

        # AQS-style combined quality score
        # Success is dominant, then structure and runtime.
        aqs = 0.7 * success + 0.15 * struct + 0.15 * rt_norm

        per_file.append(
            {
                "file": fname,
                "status": status,
                "success": success,
                "runtime": runtime,
                "runtime_norm": rt_norm,
                "structure_score": struct,
                "error_type": err_type,
                "aqs": aqs,
            }
        )

    # Global summary
    status_counts = Counter(r["status"] for r in run_results)
    total = sum(status_counts.values()) or 1
    success_rate = status_counts.get("success", 0) / total

    error_types = Counter(
        r["error_type"] for r in per_file if r["status"] != "success"
    )

    avg_struct = sum(r["structure_score"] for r in per_file) / max(1, len(per_file))
    avg_runtime = sum(r["runtime"] for r in per_file) / max(1, len(per_file))
    avg_aqs = sum(r["aqs"] for r in per_file) / max(1, len(per_file))

    summary = {
        "n_files": len(per_file),
        "status_counts": dict(status_counts),
        "success_rate": success_rate,
        "error_types": dict(error_types),
        "avg_structure_score": avg_struct,
        "avg_runtime": avg_runtime,
        "avg_aqs": avg_aqs,
    }

    return per_file, summary


def write_csv(per_file: List[Dict[str, Any]], out_csv: Path) -> None:
    if not per_file:
        return
    keys = [
        "file",
        "status",
        "success",
        "runtime",
        "runtime_norm",
        "structure_score",
        "error_type",
        "aqs",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in per_file:
            w.writerow({k: row.get(k) for k in keys})


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute metrics and summary for a JAX run")
    ap.add_argument("--run_results", type=str, default="results/run_results.json")
    ap.add_argument("--structure_json", type=str, default="results/structure_scores.json")
    ap.add_argument("--outdir", type=str, default="results")
    args = ap.parse_args()

    run_path = Path(args.run_results)
    struct_path = Path(args.structure_json)
    outdir = Path(args.outdir)

    run_results = load_json(run_path)
    struct_scores = load_json(struct_path)

    per_file, summary = compute_metrics(run_results, struct_scores)

    # Save JSON + CSV
    metrics_json = outdir / "metrics_summary.json"
    per_file_json = outdir / "metrics_per_file.json"
    per_file_csv = outdir / "metrics_per_file.csv"

    outdir.mkdir(parents=True, exist_ok=True)
    metrics_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    per_file_json.write_text(json.dumps(per_file, indent=2), encoding="utf-8")
    write_csv(per_file, per_file_csv)

    print(f"💾 summary → {metrics_json}")
    print(f"💾 per-file JSON → {per_file_json}")
    print(f"💾 per-file CSV → {per_file_csv}")


if __name__ == "__main__":
    main()