#!/usr/bin/env python3
"""
Model x Prompt comparison dashboard (NO API calls).
Reads pt2jax_results/prompt_scores.csv and produces:
 - compare_heatmap.png
 - compare_overall_by_prompt.png
 - compare_quality_by_prompt.png
 - compare_latency_by_prompt.png
 - compare_cost_by_prompt.png
 - compare_model_summary.png
 - model_prompt_compare.html
Compatible with multiple models; tolerates minor column name drift.
"""

import csv, base64, html, statistics, datetime
from pathlib import Path
from collections import defaultdict, OrderedDict

import numpy as np
import matplotlib.pyplot as plt

OUT = Path("pt2jax_results")
CSV = OUT / "prompt_scores.csv"

# Column fallbacks (keep it robust across earlier runs)
COLS = {
    "overall": ["mean_overall", "overall", "balanced_score"],
    "quality": ["mean_overall_quality", "quality", "overall_quality"],
    "latency": ["mean_latency", "latency"],
    "cost": ["mean_cost", "cost"],
}

def coerce_float(x):
    try:
        return float(x)
    except Exception:
        return None

def pick(d, keys):
    for k in keys:
        if k in d and coerce_float(d[k]) is not None:
            return coerce_float(d[k])
    return None

def load_rows():
    if not CSV.exists():
        raise SystemExit("Missing pt2jax_results/prompt_scores.csv")
    rows = []
    with CSV.open() as f:
        r = csv.DictReader(f)
        has_model = "model" in (r.fieldnames or [])
        for row in r:
            if not has_model:
                # Single-model CSV? synthesize a name
                row["model"] = "model_1"
            row["_overall"] = pick(row, COLS["overall"])
            row["_quality"] = pick(row, COLS["quality"])
            row["_latency"] = pick(row, COLS["latency"])
            row["_cost"]    = pick(row, COLS["cost"])
            rows.append(row)
    # Filter out broken rows
    rows = [r for r in rows if r["_overall"] is not None]
    if not rows:
        raise SystemExit("CSV seems to have no numeric results.")
    return rows

def stable_unique(seq):
    seen = OrderedDict()
    for x in seq:
        seen.setdefault(x, True)
    return list(seen.keys())

def pivot(rows, models, prompts, key):
    """Return dict model -> list of metric per prompt order"""
    d = {m: [np.nan]*len(prompts) for m in models}
    for i,p in enumerate(prompts):
        for m in models:
            for r in rows:
                if r["prompt"] == p and r["model"] == m:
                    d[m][i] = r[key]; break
    return d

def grouped_bar(filename, title, ylabel, series_dict, xticks, ylim=None):
    colors = plt.cm.Set2.colors
    x = np.arange(len(xticks))
    models = list(series_dict.keys())
    width = 0.8 / max(1, len(models))

    plt.figure(figsize=(12,5))
    for i,m in enumerate(models):
        y = series_dict[m]
        plt.bar(x + i*width - (len(models)-1)*width/2, y, width, label=m, color=colors[i % len(colors)])
    plt.xticks(x, xticks, rotation=25, ha="right")
    if ylim: plt.ylim(*ylim)
    plt.title(title); plt.ylabel(ylabel); plt.grid(axis="y", alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT/filename, dpi=160); plt.close()

def heatmap(filename, title, data, row_labels, col_labels):
    plt.figure(figsize=(12,6))
    arr = np.array(data)
    im = plt.imshow(arr, cmap="YlGnBu")
    plt.colorbar(im, fraction=0.046, pad=0.04, label="Overall (0–1)")
    plt.xticks(np.arange(len(col_labels)), col_labels, rotation=25, ha="right")
    plt.yticks(np.arange(len(row_labels)), row_labels)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = arr[i, j]
            if not np.isnan(val):
                plt.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)
    plt.title(title)
    plt.tight_layout(); plt.savefig(OUT/filename, dpi=160); plt.close()

def to_b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii")

def main():
    rows = load_rows()
    prompts = stable_unique([r["prompt"] for r in rows])
    models  = stable_unique([r["model"]  for r in rows])

    # Build per-prompt series by model
    overall = pivot(rows, models, prompts, "_overall")
    quality = pivot(rows, models, prompts, "_quality")
    latency = pivot(rows, models, prompts, "_latency")
    cost    = pivot(rows, models, prompts, "_cost")

    # 1) Heatmap of overall (prompts x models)
    heat = [[overall[m][i] for m in models] for i,_ in enumerate(prompts)]
    heatmap("compare_heatmap.png", "Overall score by Prompt × Model", heat, prompts, models)

    # 2-5) Grouped bars per prompt
    grouped_bar("compare_overall_by_prompt.png", "Overall (quality + efficiency) by Prompt",
                "Score (0–1)", overall, prompts, ylim=(0,1))
    grouped_bar("compare_quality_by_prompt.png", "Quality by Prompt (higher = better)",
                "Quality (0–1)", quality, prompts, ylim=(0,1))
    grouped_bar("compare_latency_by_prompt.png", "Latency by Prompt (lower = better)",
                "Seconds", latency, prompts)
    grouped_bar("compare_cost_by_prompt.png", "Cost by Prompt (lower = better)",
                "USD", cost, prompts)

    # 6) Model summary bars (averages over prompts)
    model_avg = {m: {
        "overall": np.nanmean(overall[m]),
        "quality": np.nanmean(quality[m]),
        "latency": np.nanmean(latency[m]),
        "cost":    np.nanmean(cost[m]),
    } for m in models}

    plt.figure(figsize=(11,5))
    x = np.arange(len(models)); w = 0.18
    colors = plt.cm.Set2.colors
    plt.bar(x-1.5*w, [model_avg[m]["overall"] for m in models], w, label="Overall", color=colors[0])
    plt.bar(x-0.5*w, [model_avg[m]["quality"] for m in models], w, label="Quality", color=colors[1])
    plt.bar(x+0.5*w, [model_avg[m]["latency"] for m in models], w, label="Latency (s)", color=colors[2])
    plt.bar(x+1.5*w, [model_avg[m]["cost"]    for m in models], w, label="Cost ($)", color=colors[3])
    plt.xticks(x, models, rotation=15, ha="right")
    plt.title("Model Summary (mean across prompts)")
    plt.grid(axis="y", alpha=0.3); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUT/"compare_model_summary.png", dpi=160); plt.close()

    # Leaderboard (best pair)
    best = max(rows, key=lambda r: r["_overall"])
    print("\n🏆 BEST COMBINATION")
    print(f"  Model : {best['model']}")
    print(f"  Prompt: {best['prompt']}")
    print(f"  Overall={best['_overall']:.3f}  Quality={best['_quality']:.3f}  "
          f"Latency={best['_latency']:.2f}s  Cost=${best['_cost']:.5f}")

    # HTML dashboard
    imgs = [
        "compare_heatmap.png",
        "compare_overall_by_prompt.png",
        "compare_quality_by_prompt.png",
        "compare_latency_by_prompt.png",
        "compare_cost_by_prompt.png",
        "compare_model_summary.png",
    ]
    figures = "\n".join(
        f"<figure><img src='data:image/png;base64,{to_b64(OUT/i)}'/>"
        f"<figcaption>{html.escape(i)}</figcaption></figure>"
        for i in imgs
    )
    html_doc = f"""<!doctype html><html><head>
<meta charset="utf-8"><title>PT→JAX Model × Prompt Comparison</title>
<style>
 body{{font-family:system-ui;margin:24px;line-height:1.4}}
 figure{{margin:0 0 18px}} img{{max-width:100%;border:1px solid #eee;border-radius:10px}}
 code{{background:#f6f8fa;padding:2px 6px;border-radius:6px}}
</style></head><body>
<h1>PT→JAX Model × Prompt Comparison</h1>
<p>Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S}.
 Models: <b>{", ".join(models)}</b>.
 Prompts: <b>{", ".join(prompts)}</b>.</p>
{figures}
</body></html>"""
    (OUT/"model_prompt_compare.html").write_text(html_doc, encoding="utf-8")
    print("\n✅ Saved dashboard:")
    print("  -", OUT/"model_prompt_compare.html")

if __name__ == "__main__":
    main()