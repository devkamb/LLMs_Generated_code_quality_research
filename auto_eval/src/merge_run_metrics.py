#!/usr/bin/env python
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Iterable


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_run_dir_name(dirname: str) -> Dict[str, Any]:
    """
    Expect names like:
      2025-11-23-02h44_level_1_gpt41_strict_full_n100

    We parse:
      - timestamp:  2025-11-23-02h44
      - level:      level_1
      - prompt_tag: gpt41_strict_full
      - n_samples:  100
    If parsing fails we fall back to 'unknown'.
    """
    parts = dirname.split("_")
    meta: Dict[str, Any] = {
        "run_id": dirname,
        "timestamp": "",
        "level": "unknown",
        "prompt_tag": "unknown",
        "n_samples": None,
    }

    if len(parts) < 3:
        return meta

    # timestamp is first chunk, level is second
    meta["timestamp"] = parts[0]
    meta["level"] = parts[1]

    # last part should be like "n100"
    last = parts[-1]
    if last.startswith("n"):
        try:
            meta["n_samples"] = int(last[1:])
        except ValueError:
            meta["n_samples"] = None
        prompt_parts = parts[2:-1]
    else:
        prompt_parts = parts[2:]

    if prompt_parts:
        meta["prompt_tag"] = "_".join(prompt_parts)

    return meta


def coerce_float(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return None
    try:
        return float(s)
    except ValueError:
        return value


def iter_run_rows(runs_root: Path) -> Iterable[Dict[str, Any]]:
    """
    Yield per-file metric rows for every run directory in runs_root.
    We merge:
      - metrics_per_file.json
      - ice_scores.json (optional)
      - metrics_summary.json (for high-level info like model if present)
    """
    for entry in sorted(runs_root.iterdir()):
        if not entry.is_dir():
            continue

        meta = parse_run_dir_name(entry.name)

        metrics_path = entry / "metrics_per_file.json"
        if not metrics_path.exists():
            # old or incomplete run; skip
            continue

        summary_path = entry / "metrics_summary.json"
        ice_path = entry / "ice_scores.json"

        metrics_list = load_json(metrics_path, []) or []
        ice_list = load_json(ice_path, []) or []
        summary = load_json(summary_path, {}) or {}

        # Map file → ICE dict
        ice_by_file: Dict[str, Dict[str, Any]] = {}
        for d in ice_list:
            if isinstance(d, dict) and "file" in d:
                ice_by_file[d["file"]] = d

        translate_model = summary.get("translate_model") or ""
        eval_model = summary.get("eval_model") or ""

        for m in metrics_list:
            if not isinstance(m, dict):
                continue

            file_name = m.get("file", "")
            row: Dict[str, Any] = {}
            row.update(meta)
            row.update(
                {
                    "file": file_name,
                    "status": m.get("status", ""),
                    "success": coerce_float(m.get("success")),
                    "runtime": coerce_float(m.get("runtime")),
                    "runtime_norm": coerce_float(m.get("runtime_norm")),
                    "structure_score": coerce_float(m.get("structure_score")),
                    "error_type": m.get("error_type", ""),
                    "aqs": coerce_float(m.get("aqs")),
                    "aqs_components": m.get("aqs_components", None),
                    "translate_model": m.get("translate_model", translate_model),
                    "eval_model": m.get("eval_model", eval_model),
                }
            )

            # Merge any ICE-style fields (anything starting with "ice_")
            ice = ice_by_file.get(file_name, {})
            for k, v in ice.items():
                if k == "file":
                    continue
                if k.startswith("ice_"):
                    row[k] = coerce_float(v) if isinstance(v, (int, float, str)) else v

            yield row


def write_jsonl(rows: List[Dict[str, Any]], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    # Collect all keys used across rows
    fieldnames: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    # Nice-ish order: some important columns first
    preferred_order = [
        "run_id",
        "timestamp",
        "level",
        "prompt_tag",
        "n_samples",
        "file",
        "status",
        "success",
        "runtime",
        "runtime_norm",
        "structure_score",
        "aqs",
        "ice_total",
        "ice_usefulness",
        "ice_correctness",
        "error_type",
        "translate_model",
        "eval_model",
    ]
    ordered = []
    for c in preferred_order:
        if c in fieldnames and c not in ordered:
            ordered.append(c)
    for c in fieldnames:
        if c not in ordered:
            ordered.append(c)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge per-run metrics into a single CSV/JSONL.")
    ap.add_argument("--runs_root", type=str, required=True,
                    help="Root directory containing run subdirectories (results/runs).")
    ap.add_argument("--out_csv", type=str, default="results/all_runs_metrics.csv",
                    help="Path to write merged CSV.")
    ap.add_argument("--out_jsonl", type=str, default="results/all_runs_metrics.jsonl",
                    help="Path to write merged JSONL (one row per line).")
    args = ap.parse_args()

    runs_root = Path(args.runs_root)
    out_csv = Path(args.out_csv)
    out_jsonl = Path(args.out_jsonl)

    print(f"[merge] Scanning runs in {runs_root} ...")
    rows = list(iter_run_rows(runs_root))
    print(f"[merge] Collected {len(rows)} per-file rows.")

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    write_jsonl(rows, out_jsonl)
    write_csv(rows, out_csv)

    print(f"[merge] Wrote JSONL → {out_jsonl}")
    print(f"[merge] Wrote CSV   → {out_csv}")


if __name__ == "__main__":
    main()