# src/visualize_results.py

import argparse
import csv
import json
import math
import os
from collections import defaultdict

import matplotlib.pyplot as plt


def load_metrics_csv(path):
    rows = []
    if not path or not os.path.exists(path):
        print(f"[visualize] metrics CSV not found: {path}")
        return rows

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # best effort cast of numeric fields
            for k, v in list(row.items()):
                if v is None:
                    continue
                v = v.strip()
                if v == "":
                    continue
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
            rows.append(row)

    print(f"[visualize] Loaded {len(rows)} metric rows.")
    return rows


def load_pairs_jsonl(path):
    pairs = []
    if not path or not os.path.exists(path):
        print(f"[visualize] pairs JSONL not found: {path}")
        return pairs

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                pairs.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"[visualize] Loaded {len(pairs)} pairs from {path}.")
    return pairs


# ---------- PLOTS ----------


def plot_success_rate_by_level(metrics_rows, outdir):
    """
    Compute success rate per KernelBench level from metrics CSV.
    Works whether rows are per-file or per-run, as long as there
    is a 'level' and 'success' numeric column.
    """
    if not metrics_rows:
        print("[plot_success_rate_by_level] No metrics rows, skipping.")
        return

    per_level = defaultdict(lambda: {"success_sum": 0.0, "count": 0})

    for row in metrics_rows:
        level = str(row.get("level", "")).strip()
        if not level:
            continue
        success = row.get("success")
        try:
            success = float(success)
        except (TypeError, ValueError):
            continue
        per_level[level]["success_sum"] += success
        per_level[level]["count"] += 1

    levels = sorted(per_level.keys())
    if not levels:
        print("[plot_success_rate_by_level] No levels found, skipping.")
        return

    success_rates = []
    for lvl in levels:
        s = per_level[lvl]["success_sum"]
        c = per_level[lvl]["count"]
        success_rates.append(s / c if c > 0 else 0.0)

    plt.figure(figsize=(6, 3))
    plt.bar(levels, success_rates)
    plt.ylim(0.0, 1.0)
    plt.ylabel("Success rate")
    plt.xlabel("KernelBench level")
    plt.title("Execution success rate by level")
    plt.tight_layout()

    out_path = os.path.join(outdir, "success_rate_by_level.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] wrote {out_path}")


def plot_pairs_count_by_level(pairs, outdir):
    if not pairs:
        print("[plot_pairs_count_by_level] No pairs, skipping.")
        return

    per_level = defaultdict(int)
    for p in pairs:
        lvl = str(p.get("level", "")).strip()
        if lvl:
            per_level[lvl] += 1

    levels = sorted(per_level.keys())
    counts = [per_level[lvl] for lvl in levels]

    plt.figure(figsize=(6, 3))
    plt.bar(levels, counts)
    plt.ylabel("Pairs")
    plt.xlabel("KernelBench level")
    plt.title("Number of high-quality pairs by level")
    plt.tight_layout()

    out_path = os.path.join(outdir, "pairs_count_by_level.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] wrote {out_path}")


def plot_aqs_hist_by_level_from_pairs(pairs, outdir):
    """
    Histogram of AQS, split by level, using ONLY the 256 high-quality pairs.
    This is what you asked for: see distribution inside each level.
    """
    if not pairs:
        print("[plot_aqs_hist_by_level_from_pairs] No pairs, skipping.")
        return

    # Collect AQS per level
    aqs_by_level = defaultdict(list)
    for p in pairs:
        lvl = str(p.get("level", "")).strip()
        if not lvl:
            continue
        aqs = p.get("aqs")
        try:
            aqs = float(aqs)
        except (TypeError, ValueError):
            continue
        aqs_by_level[lvl].append(aqs)

    levels = sorted(aqs_by_level.keys())
    if not levels:
        print("[plot_aqs_hist_by_level_from_pairs] No AQS values, skipping.")
        return

    # Global min/max to keep x-axis comparable
    all_aqs = [v for lst in aqs_by_level.values() for v in lst]
    xmin = min(all_aqs)
    xmax = max(all_aqs)

    n_levels = len(levels)
    ncols = 2
    nrows = int(math.ceil(n_levels / ncols))

    plt.figure(figsize=(8, 3 * nrows))

    for idx, lvl in enumerate(levels):
        ax = plt.subplot(nrows, ncols, idx + 1)
        vals = aqs_by_level[lvl]
        ax.hist(vals, bins=10)
        ax.set_title(f"{lvl} (n={len(vals)})")
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("AQS")
        ax.set_ylabel("Count")

    plt.suptitle("AQS distribution by level (high-quality pairs)")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    out_path = os.path.join(outdir, "aqs_hist_by_level.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] wrote {out_path}")


def plot_aqs_box_by_level_from_pairs(pairs, outdir):
    """
    Boxplot of AQS by level using the 256 high-quality pairs.
    """
    if not pairs:
        print("[plot_aqs_box_by_level_from_pairs] No pairs, skipping.")
        return

    aqs_by_level = defaultdict(list)
    for p in pairs:
        lvl = str(p.get("level", "")).strip()
        if not lvl:
            continue
        aqs = p.get("aqs")
        try:
            aqs = float(aqs)
        except (TypeError, ValueError):
            continue
        aqs_by_level[lvl].append(aqs)

    levels = sorted(aqs_by_level.keys())
    if not levels:
        print("[plot_aqs_box_by_level_from_pairs] No AQS values, skipping.")
        return

    data = [aqs_by_level[lvl] for lvl in levels]

    plt.figure(figsize=(6, 3))
    # one box per level
    plt.boxplot(data, tick_labels=levels, showmeans=True)
    plt.xlabel("KernelBench level")
    plt.ylabel("AQS")
    plt.title("AQS by level (high-quality pairs)")
    plt.tight_layout()

    out_path = os.path.join(outdir, "aqs_box_by_level.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[visualize] wrote {out_path}")


# ---------- CLI ----------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", required=False, help="all_runs_metrics.csv")
    parser.add_argument("--pairs_jsonl", required=False, help="kernelbench_pytorch_jax_pairs.jsonl")
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    metrics_rows = load_metrics_csv(args.metrics_csv) if args.metrics_csv else []
    pairs = load_pairs_jsonl(args.pairs_jsonl) if args.pairs_jsonl else []

    # 1) success rate across the full evaluation (uses metrics CSV)
    plot_success_rate_by_level(metrics_rows, args.outdir)

    # 2) AQS distribution + boxplot, using ONLY the accepted 256 pairs
    plot_aqs_hist_by_level_from_pairs(pairs, args.outdir)
    plot_aqs_box_by_level_from_pairs(pairs, args.outdir)

    # 3) count of pairs by level
    plot_pairs_count_by_level(pairs, args.outdir)

    print(f"[visualize] All done. Figures in: {args.outdir}")


if __name__ == "__main__":
    main()