#!/usr/bin/env python3
"""
Make a client-ready HTML report from existing results.
- Reads: pt2jax_results/prompt_scores.csv
- Embeds existing PNGs (quality/latency/cost/tradeoff) as base64
- Writes: pt2jax_results/report.html
No API calls; zero extra credits.
"""
import base64, csv, datetime, html
from pathlib import Path

OUTDIR = Path("pt2jax_results")
CSV_PATH = OUTDIR / "prompt_scores.csv"
IMG_QUALITY  = OUTDIR / "prompt_quality.png"
IMG_LATENCY  = OUTDIR / "prompt_latency.png"
IMG_COST     = OUTDIR / "prompt_cost.png"
IMG_TRADEOFF = OUTDIR / "prompt_tradeoff.png"
HTML_PATH    = OUTDIR / "report.html"

def b64(p: Path) -> str:
    if not p.exists():
        return ""
    return base64.b64encode(p.read_bytes()).decode("ascii")

def fmt(x, n=3):
    try:
        return f"{float(x):.{n}f}"
    except:
        return html.escape(str(x))

def main():
    if not CSV_PATH.exists():
        raise SystemExit(f"Missing {CSV_PATH}. Run your eval once, then rerun this.")

    # Read rows from CSV
    rows = []
    with CSV_PATH.open() as f:
        rdr = csv.DictReader(f)
        for row in rdr:
            rows.append(row)
    if not rows:
        raise SystemExit("CSV is empty.")

    # Pick best by mean_overall
    key = "mean_overall" if "mean_overall" in rows[0] else "overall"
    best = max(rows, key=lambda r: float(r[key]))
    best_name = best.get("prompt", "unknown")
    best_score = float(best[key])

    # Columns we’ll show if present
    preferred_cols = [
        "prompt",
        "mean_overall", "std_overall",
        "mean_overall_quality",
        "mean_latency", "std_latency",
        "mean_cost", "mean_tokens",
    ]
    cols = [c for c in preferred_cols if c in rows[0]]

    # Build table
    th = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    trs = []
    for r in rows:
        tds = "".join(f"<td>{fmt(r.get(c,''), 4)}</td>" for c in cols)
        trs.append(f"<tr>{tds}</tr>")
    table_html = f"""
    <table>
      <thead><tr>{th}</tr></thead>
      <tbody>
        {''.join(trs)}
      </tbody>
    </table>
    """

    # Load images (if they exist)
    img_quality   = b64(IMG_QUALITY)
    img_latency   = b64(IMG_LATENCY)
    img_cost      = b64(IMG_COST)
    img_tradeoff  = b64(IMG_TRADEOFF)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    def fig(img_b64, caption):
        if not img_b64:
            return f"<div class='missing'>Missing: {html.escape(caption)}</div>"
        return f"<figure><img src='data:image/png;base64,{img_b64}'/><figcaption>{html.escape(caption)}</figcaption></figure>"

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>PT→JAX Prompt Evaluation Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; }}
  h1 {{ margin-bottom: 0; }}
  .meta {{ color:#555; margin: 6px 0 18px; }}
  .badge {{ display:inline-block; background:#eef; padding:4px 8px; border-radius:8px; margin-left:8px; }}
  section {{ margin: 28px 0; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
  th {{ background: #f6f6f6; }}
  .grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; }}
  img {{ width:100%; height:auto; border:1px solid #eee; border-radius:8px; }}
  .missing {{ color:#999; border:1px dashed #ccc; padding:12px; border-radius:8px; text-align:center; }}
</style>
</head>
<body>
  <h1>PT→JAX Prompt Evaluation</h1>
  <div class="meta">
    <div>Date: {now}</div>
    <div>Best Prompt: <b>{html.escape(best_name)}</b> (overall={best_score:.3f})</div>
  </div>

  <section>
    <h2>Summary Table</h2>
    {table_html}
  </section>

  <section>
    <h2>Quality / Latency / Cost</h2>
    <div class="grid">
      {fig(img_quality,  "Overall quality per prompt")}
      {fig(img_latency,  "Mean latency (seconds)")}
      {fig(img_cost,     "Mean API cost (USD)")}
    </div>
  </section>

  <section>
    <h2>Trade-off: Quality vs Latency</h2>
    {fig(img_tradeoff, "Quality vs Latency")}
  </section>

  <footer class="meta">Generated from existing artifacts. No API calls were made.</footer>
</body>
</html>
"""
    HTML_PATH.write_text(html_doc, encoding="utf-8")
    print(f"✅ Wrote {HTML_PATH}")

if __name__ == "__main__":
    main()