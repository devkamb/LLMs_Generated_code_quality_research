#!/usr/bin/env python3
import csv, base64, datetime, html
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUTDIR = Path("pt2jax_results")
CSV = OUTDIR / "prompt_scores.csv"

def load_rows():
    rows = []
    with CSV.open() as f:
        r = csv.DictReader(f)
        headers = [h.strip() for h in r.fieldnames or []]
        has_model = "model" in headers
        for row in r:
            # coerce floats
            for k,v in list(row.items()):
                try: row[k] = float(v)
                except: pass
            if not has_model:
                row["model"] = "model_1"      # synthesize for single-model CSV
            rows.append(row)
    if not rows:
        raise SystemExit("CSV empty.")
    return rows

def series(rows, prompts, models, metric):
    d = {m: [0.0]*len(prompts) for m in models}
    for i,p in enumerate(prompts):
        for m in models:
            r = next(rr for rr in rows if rr["prompt"]==p and rr["model"]==m)
            d[m][i] = float(r[metric])
    return d

def grouped_bar(save_as, title, ylabel, dct, prompts, models, ylim=None):
    x = np.arange(len(prompts))
    width = 0.8 / max(1, len(models))
    plt.figure(figsize=(10,5))
    for i,m in enumerate(models):
        plt.bar(x + i*width - (len(models)-1)*width/2, dct[m], width, label=m)
    plt.xticks(x, prompts, rotation=25, ha="right")
    if ylim: plt.ylim(*ylim)
    plt.title(title); plt.ylabel(ylabel); plt.grid(axis="y", alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUTDIR / save_as, dpi=160); plt.close()

def scatter_tradeoff(save_as, rows, prompts, models):
    plt.figure(figsize=(8,5.5))
    colors = plt.cm.tab10.colors
    for mi,m in enumerate(models):
        xs, ys = [], []
        for p in prompts:
            r = next(rr for rr in rows if rr["prompt"]==p and rr["model"]==m)
            xs.append(float(r["mean_latency"]))
            ys.append(float(r["mean_overall"]))
        plt.scatter(xs, ys, s=110, color=colors[mi%len(colors)], label=m)
        for j,p in enumerate(prompts):
            plt.text(xs[j]+0.03, ys[j], p, fontsize=8, color=colors[mi%len(colors)])
    plt.xlabel("Mean Latency (s)")
    plt.ylabel("Overall (0–1)")
    plt.title("Trade-off: Overall vs Latency (colored by model)")
    plt.grid(alpha=0.35); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUTDIR / save_as, dpi=160); plt.close()

def b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode("ascii") if p.exists() else ""

def main():
    if not CSV.exists():
        raise SystemExit("Missing pt2jax_results/prompt_scores.csv — run the evaluator once.")
    rows = load_rows()
    prompts = sorted({r["prompt"] for r in rows})
    # use stable order; if CSV had no model, we synthesized "model_1"
    models  = list(dict.fromkeys([r["model"] for r in rows]))

    qual = series(rows, prompts, models, "mean_overall_quality")
    lat  = series(rows, prompts, models, "mean_latency")
    cost = series(rows, prompts, models, "mean_cost")
    overall = series(rows, prompts, models, "mean_overall")

    grouped_bar("compare_quality.png", "Quality by Prompt (higher = better)",
                "Quality (0–1)", qual, prompts, models, ylim=(0,1))
    grouped_bar("compare_latency.png", "Latency by Prompt (lower = better)",
                "Seconds", lat, prompts, models)
    grouped_bar("compare_cost.png", "Cost by Prompt (lower = better)",
                "USD", cost, prompts, models)
    grouped_bar("compare_overall.png", "Overall (quality + efficiency)",
                "Score (0–1)", overall, prompts, models, ylim=(0,1))
    scatter_tradeoff("compare_tradeoff.png", rows, prompts, models)

    imgs = ["compare_overall.png","compare_quality.png","compare_latency.png",
            "compare_cost.png","compare_tradeoff.png"]
    html_doc = f"""<!doctype html><html><head>
<meta charset="utf-8"><title>PT→JAX Multi-Model Comparison</title>
<style>body{{font-family:system-ui;margin:24px}}figure{{margin:0 0 16px}}
img{{max-width:100%;border:1px solid #eee;border-radius:8px}}</style>
</head><body>
<h1>PT→JAX Multi-Model Comparison</h1>
<p>Generated {datetime.datetime.now():%Y-%m-%d %H:%M:%S}. Models compared:
<b>{", ".join(models)}</b></p>
""" + "".join(
    f"<figure><img src='data:image/png;base64,{b64(OUTDIR/i)}'/><figcaption>{i}</figcaption></figure>"
    for i in imgs
) + "</body></html>"
    (OUTDIR/"compare_report.html").write_text(html_doc, encoding="utf-8")
    print("✅ Saved:", *(str(OUTDIR/x) for x in imgs), str(OUTDIR/"compare_report.html"), sep="\n - ")

if __name__ == "__main__":
    main()