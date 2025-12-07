#!/usr/bin/env python
"""
aggregate_metrics.py

Combine:
  - execution results (run_results.json)
  - structure scores (structure_scores.json)
  - optional ICE-style LLM scores (ice_scores.json)

and produce:
  - metrics_per_file.json
  - metrics_per_file.csv
  - metrics_summary.json
"""

import json
import csv
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _index_by_file(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for r in records:
        fname = r.get("file")
        if not fname:
            continue
        out[fname] = r
    return out


def _runtime_stats(records: List[Dict[str, Any]]):
    rts = [r.get("runtime", 0.0) for r in records if r.get("status") == "success"]
    if not rts:
        return 0.0, 1.0
    return min(rts), max(rts)


def _minmax(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.5
    return max(0.0, min(1.0, (x - lo) / (hi - lo)))


def _normalize_struct(struct_score: float, lo: float, hi: float) -> float:
    # If we have a range from structure_scores.json, we can minmax it.
    return _minmax(struct_score, lo, hi)


def _summary_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": sum(values) / len(values),
        "min": min(values),
        "max": max(values),
    }


def aggregate(
    run_results_path: Path,
    structure_path: Path,
    outdir: Path,
    ice_scores_path: Optional[Path] = None,
):
    run_results = _load_json(run_results_path)       # list of dicts
    struct_scores = _load_json(structure_path)       # list of dicts: {file, structure_score}
    struct_index = {r["file"]: r["score"] for r in struct_scores}

    ice_index: Dict[str, Dict[str, Any]] = {}
    if ice_scores_path is not None and ice_scores_path.exists():
        ice_records = _load_json(ice_scores_path)   # list of dicts: {file, usefulness, functional_correctness, ice_avg, ...}
        ice_index = _index_by_file(ice_records)

    rt_min, rt_max = _runtime_stats(run_results)
    # structure range for normalization
    s_vals = list(struct_index.values())
    s_min = min(s_vals) if s_vals else 0.0
    s_max = max(s_vals) if s_vals else 1.0

    per_file: List[Dict[str, Any]] = []

    for rec in run_results:
        fname = rec.get("file")
        status = rec.get("status", "error")
        runtime = float(rec.get("runtime", 0.0))

        success = 1.0 if status == "success" else 0.0
        is_error = 1.0 if status == "error" else 0.0
        is_timeout = 1.0 if status == "timeout" else 0.0
        is_crash = 1.0 if status == "crash" else 0.0

        struct_score = float(struct_index.get(fname, 0.0))
        struct_norm = _normalize_struct(struct_score, s_min, s_max)

        rt_norm = 1.0 - _minmax(runtime, rt_min, rt_max)  # faster → closer to 1

        # basic error type classification
        err_msg = rec.get("error", "") or ""
        if "ModuleNotFoundError" in err_msg:
            err_type = "ModuleNotFoundError"
        elif "ZeroDivisionError" in err_msg:
            err_type = "ZeroDivisionError"
        elif "Execution timed out" in err_msg or status == "timeout":
            err_type = "Timeout"
        elif status in {"error", "crash"}:
            err_type = "OtherError"
        else:
            err_type = "none"

        # Legacy AQS: mostly execution + runtime + structure
        # weights roughly tuned by eye
        aqs_legacy = (
            0.55 * success
            + 0.05 * (1.0 - is_error)
            + 0.05 * (1.0 - is_timeout)
            + 0.10 * rt_norm
            + 0.25 * struct_norm
        )

        # ICE-style metrics (if available)
        ice_rec = ice_index.get(fname)
        if ice_rec is not None:
            u = float(ice_rec.get("usefulness", 0.0))
            f = float(ice_rec.get("functional_correctness", 0.0))
            ice_avg_raw = float(ice_rec.get("ice_avg", (u + f) / 2.0))
            # normalize 0–4 -> 0–1
            ice_norm = max(0.0, min(1.0, ice_avg_raw / 4.0))
        else:
            u = f = ice_avg_raw = 0.0
            ice_norm = 0.0

        # New AQS that uses ICE:
        #   - success is dominant
        #   - runtime & structure still matter
        #   - LLM quality score is an extra signal
        aqs_ice = (
            0.50 * success
            + 0.15 * rt_norm
            + 0.15 * struct_norm
            + 0.20 * ice_norm
        )

        per_file.append({
            "file": fname,
            "status": status,
            "success": success,
            "runtime": runtime,
            "runtime_norm": rt_norm,
            "structure_score": struct_score,
            "structure_norm": struct_norm,
            "error_type": err_type,
            "aqs_legacy": aqs_legacy,
            "usefulness": u,
            "functional_correctness": f,
            "ice_avg_raw": ice_avg_raw,
            "ice_norm": ice_norm,
            "aqs_ice": aqs_ice,
        })

    # Write per-file JSON
    outdir.mkdir(parents=True, exist_ok=True)
    per_file_path = outdir / "metrics_per_file.json"
    per_file_path.write_text(json.dumps(per_file, indent=2), encoding="utf-8")

    # Write CSV
    csv_path = outdir / "metrics_per_file.csv"
    fieldnames = list(per_file[0].keys()) if per_file else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_file:
            writer.writerow(row)

    # Summary
    succ_vals = [r["success"] for r in per_file]
    rt_vals = [r["runtime"] for r in per_file if r["status"] == "success"]
    struct_vals = [r["structure_score"] for r in per_file]
    legacy_vals = [r["aqs_legacy"] for r in per_file]
    ice_vals = [r["aqs_ice"] for r in per_file]

    summary = {
        "count": len(per_file),
        "success_rate": sum(succ_vals) / len(succ_vals) if succ_vals else 0.0,
        "runtime_stats": _summary_stats(rt_vals),
        "structure_stats": _summary_stats(struct_vals),
        "aqs_legacy_stats": _summary_stats(legacy_vals),
        "aqs_ice_stats": _summary_stats(ice_vals),
    }

    summary_path = outdir / "metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"✅ wrote per-file metrics → {per_file_path}")
    print(f"✅ wrote CSV            → {csv_path}")
    print(f"✅ wrote summary        → {summary_path}")