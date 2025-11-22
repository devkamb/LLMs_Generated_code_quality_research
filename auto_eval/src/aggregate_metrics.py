#!/usr/bin/env python
"""
Aggregate execution + structure metrics into per-file scores and summaries.

Inputs
------
--base_json:      run_results.json (list of dicts from runcode.py)
--structure_json: structure_scores.json (optional; file -> structure score)
--outdir:         directory to write metrics_per_file.csv, metrics_summary.json, summary.txt

We *accept* but do not currently use:
--after_json, --before_code_dir, --after_code_dir
so autorefine runs don't break.

Output
------
metrics_per_file.csv : per-file metrics, including a normalized quality_score in [0, 1]
metrics_summary.json : aggregate stats
summary.txt          : human-readable summary
"""

import argparse
import csv
import json
import os
from collections import defaultdict
from statistics import mean
from typing import Dict, List, Any


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_runtime(runtimes: List[float]) -> Dict[str, float]:
    """
    Given a list of runtimes, return a mapping from index->normalized score in [0,1],
    where 1 is fastest and 0 is slowest. If all runtimes are identical, everyone gets 1.
    """
    if not runtimes:
        return {}

    mn = min(runtimes)
    mx = max(runtimes)
    if mx <= mn:
        return {i: 1.0 for i in range(len(runtimes))}

    norm = {}
    for i, rt in enumerate(runtimes):
        # lower runtime => higher score
        s = 1.0 - (rt - mn) / (mx - mn)
        norm[i] = max(0.0, min(1.0, s))
    return norm


def compute_metrics(
    base_data: List[Dict[str, Any]],
    structure_scores: Dict[str, float],
) -> List[Dict[str, Any]]:
    """
    Turn raw run_results + structure_scores into per-file metric rows.

    Final quality score is:

        quality = w_succ * succ
                  + w_struct * struct_norm
                  + w_rt * rt_norm

    with weights chosen so that execution success dominates.
    """
    # Collect raw runtimes (use 0.0 for missing to keep things simple)
    runtimes = [float(d.get("runtime", 0.0) or 0.0) for d in base_data]
    rt_norm_map = normalize_runtime(runtimes)

    rows = []
    for idx, d in enumerate(base_data):
        fname = d.get("file", "")
        status = d.get("status", "unknown")
        runtime = float(d.get("runtime", 0.0) or 0.0)
        struct = float(structure_scores.get(fname, 0.0) or 0.0)

        succ = 1.0 if status == "success" else 0.0
        rt_score = rt_norm_map.get(idx, 0.0)
        struct_score = max(0.0, min(1.0, struct))

        # You can tweak these weights if you want a different tradeoff
        w_succ = 0.6
        w_struct = 0.25
        w_rt = 0.15

        quality = (
            w_succ * succ
            + w_struct * struct_score
            + w_rt * rt_score
        )

        row = {
            "file": fname,
            "status": status,
            "runtime": runtime,
            "structure_raw": struct,
            "succ": succ,
            "rt_score": rt_score,
            "struct_score": struct_score,
            "quality_score": quality,
        }
        rows.append(row)

    return rows


def write_csv(rows: List[Dict[str, Any]], out_path: str):
    if not rows:
        return
    fieldnames = [
        "file",
        "status",
        "runtime",
        "structure_raw",
        "succ",
        "rt_score",
        "struct_score",
        "quality_score",
    ]
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}

    n_total = len(rows)
    n_success = sum(1 for r in rows if r["status"] == "success")
    success_rate = n_success / n_total

    runtimes = [r["runtime"] for r in rows]
    struct_scores = [r["struct_score"] for r in rows]
    qualities = [r["quality_score"] for r in rows]

    # Group by "kb_level_x" prefix if present
    by_group = defaultdict(list)
    for r in rows:
        fname = r["file"]
        # e.g. "kb_level_1_0005_jax.py" -> "kb_level_1"
        parts = fname.split("_")
        if len(parts) >= 3 and parts[0] == "kb" and parts[1] == "level":
            group = "_".join(parts[:3])  # kb_level_1
        else:
            group = "other"
        by_group[group].append(r)

    group_stats = {}
    for g, rs in by_group.items():
        g_total = len(rs)
        g_succ = sum(1 for r in rs if r["status"] == "success")
        group_stats[g] = {
            "n": g_total,
            "n_success": g_succ,
            "success_rate": g_succ / g_total if g_total else 0.0,
            "avg_quality": mean(r["quality_score"] for r in rs),
        }

    summary = {
        "n_total": n_total,
        "n_success": n_success,
        "success_rate": success_rate,
        "avg_runtime": mean(runtimes),
        "avg_struct_score": mean(struct_scores),
        "avg_quality_score": mean(qualities),
        "group_stats": group_stats,
    }
    return summary


def write_summary_txt(summary: Dict[str, Any], out_path: str):
    if not summary:
        return
    lines = []
    lines.append(f"Total files: {summary['n_total']}")
    lines.append(f"Successes:   {summary['n_success']} ({summary['success_rate']*100:.1f}%)")
    lines.append(f"Avg runtime: {summary['avg_runtime']:.3f} s")
    lines.append(f"Avg struct:  {summary['avg_struct_score']:.3f}")
    lines.append(f"Avg quality: {summary['avg_quality_score']:.3f}")
    lines.append("")
    lines.append("Per-group stats:")
    for g, st in summary["group_stats"].items():
        lines.append(
            f"  {g}: n={st['n']}, "
            f"succ={st['n_success']} ({st['success_rate']*100:.1f}%), "
            f"avg_quality={st['avg_quality']:.3f}"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_json", required=True, help="Path to run_results.json")
    ap.add_argument("--structure_json", default=None, help="Optional structure_scores.json")
    ap.add_argument("--outdir", required=True, help="Output directory")

    # accepted but ignored for now (to keep autorefine CLI compatible)
    ap.add_argument("--after_json", default=None)
    ap.add_argument("--before_code_dir", default=None)
    ap.add_argument("--after_code_dir", default=None)

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    base_data = load_json(args.base_json)
    if not isinstance(base_data, list):
        raise ValueError("base_json should contain a list of dicts")

    structure_scores = {}
    if args.structure_json and os.path.exists(args.structure_json):
        structure_scores = load_json(args.structure_json)
        # allow list-of-dicts or dict mapping
        if isinstance(structure_scores, list):
            tmp = {}
            for row in structure_scores:
                fname = row.get("file")
                score = row.get("structure_score") or row.get("score")
                if fname is not None and score is not None:
                    tmp[fname] = float(score)
            structure_scores = tmp
        elif isinstance(structure_scores, dict):
            # assume already file -> score
            structure_scores = {
                k: float(v) for k, v in structure_scores.items()
            }
        else:
            raise ValueError("structure_json must be list or dict")

    rows = compute_metrics(base_data, structure_scores)

    csv_path = os.path.join(args.outdir, "metrics_per_file.csv")
    write_csv(rows, csv_path)

    summary = summarize(rows)
    summary_json = os.path.join(args.outdir, "metrics_summary.json")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    summary_txt = os.path.join(args.outdir, "summary.txt")
    write_summary_txt(summary, summary_txt)

    print(f"✅ Wrote per-file metrics → {csv_path}")
    print(f"✅ Wrote metrics summary → {summary_json}")
    print(f"✅ Wrote text summary    → {summary_txt}")


if __name__ == "__main__":
    main()