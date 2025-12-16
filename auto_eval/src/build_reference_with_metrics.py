#!/usr/bin/env python
"""
Build a paired PyTorch↔JAX dataset with attached metrics.

For a given run directory (produced by run_quality.sh), we assume:

- run_dir/run_results.json           : execution results
- run_dir/structure_scores.json      : structure scores (optional but recommended)
- run_dir/metrics_per_file.csv       : per-file metrics from aggregate_metrics.py
- data/pytorch_samples/kb_... .py    : source PyTorch snippets
- data/jax_outputs/kb_..._jax.py     : JAX translations

We output a JSONL file with records of the form:

{
  "id": "kb_level_1_0005",
  "level": "kb_level_1",
  "file": "kb_level_1_0005_jax.py",
  "pytorch": "<pytorch code>",
  "jax": "<jax code>",
  "metrics": { ... }
}
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, Any, List


def load_metrics_csv(path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Load metrics_per_file.csv into a dict keyed by JAX filename.
    """
    metrics: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        raise FileNotFoundError(f"metrics_per_file.csv not found at {path}")

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fname = row.get("file")
            if not fname:
                continue
            # Convert numeric fields if present
            for key in ["runtime", "structure_raw", "succ", "rt_score", "struct_score", "quality_score"]:
                if key in row and row[key] != "":
                    try:
                        row[key] = float(row[key])
                    except ValueError:
                        pass
            metrics[fname] = row
    return metrics


def detect_id_and_level(jax_fname: str):
    """
    For names like 'kb_level_1_0005_jax.py', return:

        id = 'kb_level_1_0005'
        level = 'kb_level_1'

    If the pattern doesn't match, we fall back to simple defaults.
    """
    stem = jax_fname
    if stem.endswith(".py"):
        stem = stem[:-3]
    if stem.endswith("_jax"):
        stem = stem[:-4]

    parts = stem.split("_")
    if len(parts) >= 4 and parts[0] == "kb" and parts[1] == "level":
        level = "_".join(parts[:3])      # kb_level_1
        example_id = "_".join(parts[:4]) # kb_level_1_0005
    else:
        level = "unknown"
        example_id = stem
    return example_id, level


def build_dataset(
    run_dir: Path,
    pytorch_dir: Path,
    jax_dir: Path,
    out_path: Path,
):
    metrics_path = run_dir / "metrics_per_file.csv"
    metrics_map = load_metrics_csv(metrics_path)

    pytorch_dir = pytorch_dir.resolve()
    jax_dir = jax_dir.resolve()

    records: List[Dict[str, Any]] = []
    missing_pt = 0
    missing_metrics = 0

    for jax_file in sorted(jax_dir.glob("*.py")):
        jax_name = jax_file.name
        if not jax_name.endswith("_jax.py"):
            # Skip sentinel tests or anything not following the pattern
            continue

        # Match PyTorch source
        base_name = jax_name.replace("_jax.py", ".py")
        pt_path = pytorch_dir / base_name
        if not pt_path.exists():
            missing_pt += 1
            continue

        # Match metrics row
        metrics = metrics_map.get(jax_name)
        if metrics is None:
            missing_metrics += 1
            # You *could* skip here, but it's usually better to include the code
            # and just leave metrics partially empty.
            metrics = {}

        with pt_path.open("r", encoding="utf-8") as f:
            pytorch_code = f.read()
        with jax_file.open("r", encoding="utf-8") as f:
            jax_code = f.read()

        example_id, level = detect_id_and_level(jax_name)

        rec = {
            "id": example_id,
            "level": level,
            "file": jax_name,
            "pytorch": pytorch_code,
            "jax": jax_code,
            "metrics": metrics,
        }
        records.append(rec)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"✅ Wrote {len(records)} examples → {out_path}")
    if missing_pt:
        print(f"⚠️  Missing {missing_pt} matching PyTorch files (skipped).")
    if missing_metrics:
        print(f"⚠️  Missing metrics for {missing_metrics} JAX files (metrics field may be empty).")


def main():
    ap = argparse.ArgumentParser(description="Build paired PyTorch↔JAX dataset with metrics.")
    ap.add_argument("--run_dir", required=True, help="results/runs/... directory for a single run")
    ap.add_argument("--pytorch_dir", default="data/pytorch_samples", help="Directory with PyTorch .py files")
    ap.add_argument("--jax_dir", default="data/jax_outputs", help="Directory with JAX .py files")
    ap.add_argument("--out", required=True, help="Path to output JSONL")

    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pytorch_dir = Path(args.pytorch_dir)
    jax_dir = Path(args.jax_dir)
    out_path = Path(args.out)

    build_dataset(run_dir, pytorch_dir, jax_dir, out_path)


if __name__ == "__main__":
    main()