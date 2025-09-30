import csv
import os
from dataclasses import dataclass
from typing import List, Dict
from pathlib import Path
import math
import json

# Minimal, dependency-light HTML report generator for results.csv
# Expected columns (flexible): model, framework, sample_id, status, syntax_ok,
# forward_eq, grad_eq, jit_eq, runtime_ms, tokens_in, tokens_out, cost_usd, notes

@dataclass
class Row:
    model: str = ""
    framework: str = ""
    sample_id: str = ""
    status: str = ""
    syntax_ok: str = ""
    forward_eq: str = ""
    grad_eq: str = ""
    jit_eq: str = ""
    runtime_ms: float = math.nan
    tokens_in: float = math.nan
    tokens_out: float = math.nan
    cost_usd: float = math.nan
    notes: str = ""

def _coerce_float(v: str):
    try:
        return float(v)
    except Exception:
        return math.nan

def load_results(csv_path: str) -> List[Row]:
    rows: List[Row] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for d in r:
            rows.append(Row(
                model=d.get("model",""),
                framework=d.get("framework",""),
                sample_id=d.get("sample_id",""),
                status=d.get("status",""),
                syntax_ok=d.get("syntax_ok",""),
                forward_eq=d.get("forward_eq",""),
                grad_eq=d.get("grad_eq",""),
                jit_eq=d.get("jit_eq",""),
                runtime_ms=_coerce_float(d.get("runtime_ms","")),
                tokens_in=_coerce_float(d.get("tokens_in","")),
                tokens_out=_coerce_float(d.get("tokens_out","")),
                cost_usd=_coerce_float(d.get("cost_usd","")),
                notes=d.get("notes",""),
            ))
    return rows

def _boolish(s: str) -> bool:
    return str(s).strip().lower() in {"1","true","yes","y","pass","ok","passed"}

def summarize(rows: List[Row]) -> Dict:
    by_model: Dict[str, List[Row]] = {}
    for r in rows:
        by_model.setdefault(r.model, []).append(r)
    summary = {}
    for m, rr in by_model.items():
        n = len(rr)
        def rate(key):
            vals = [_boolish(getattr(r,key)) for r in rr]
            return (sum(vals) / max(1,n)) if n else 0.0
        # averages w/ NaN-safe counting
        run_vals = [r.runtime_ms for r in rr if not math.isnan(r.runtime_ms)]
        cost_vals = [r.cost_usd for r in rr if not math.isnan(r.cost_usd)]
        summary[m] = {
            "count": n,
            "pass_rate": {
                "syntax_ok": rate("syntax_ok"),
                "forward_eq": rate("forward_eq"),
                "grad_eq": rate("grad_eq"),
                "jit_eq": rate("jit_eq"),
            },
            "avg_runtime_ms": (sum(run_vals)/len(run_vals)) if run_vals else None,
            "avg_cost_usd": (sum(cost_vals)/len(cost_vals)) if cost_vals else None,
        }
    return summary

def render_html(rows: List[Row], out_path: str):
    summary = summarize(rows)
    table_rows = []
    for r in rows:
        table_rows.append(f"""
        <tr>
          <td>{r.model}</td>
          <td>{r.framework}</td>
          <td>{r.sample_id}</td>
          <td>{r.status}</td>
          <td>{r.syntax_ok}</td>
          <td>{r.forward_eq}</td>
          <td>{r.grad_eq}</td>
          <td>{r.jit_eq}</td>
          <td>{'' if math.isnan(r.runtime_ms) else round(r.runtime_ms,2)}</td>
          <td>{'' if math.isnan(r.tokens_in) else int(r.tokens_in)}</td>
          <td>{'' if math.isnan(r.tokens_out) else int(r.tokens_out)}</td>
          <td>{'' if math.isnan(r.cost_usd) else f"${r.cost_usd:.4f}"}</td>
          <td>{r.notes}</td>
        </tr>
        """)
    summary_json = json.dumps(summary, indent=2)

    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Code-Gen Benchmark Report</title>
  <style>
    body {{ font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 24px; }}
    h1 {{ margin: 0 0 8px; }}
    .card {{ border: 1px solid #ddd; border-radius: 12px; padding: 16px; margin: 12px 0; box-shadow: 0 1px 4px rgba(0,0,0,.04); }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ border-bottom: 1px solid #eee; padding: 8px; text-align: left; font-size: 14px; }}
    th {{ background: #fafafa; position: sticky; top: 0; }}
    .small {{ color: #666; font-size: 12px; }}
    code, pre {{ background: #0b1020; color: #d8e1ff; border-radius: 8px; padding: 12px; display:block; overflow:auto; }}
  </style>
</head>
<body>
  <h1>Code-Gen Benchmark Report</h1>
  <div class="small">Generated from results.csv</div>

  <div class="card">
    <h3>Summary (by model)</h3>
    <pre>{summary_json}</pre>
  </div>

  <div class="card">
    <h3>All Runs</h3>
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Framework</th><th>Sample</th><th>Status</th>
          <th>Syntax</th><th>Forward</th><th>Grad</th><th>JIT</th>
          <th>Runtime (ms)</th><th>Tok In</th><th>Tok Out</th><th>Cost</th><th>Notes</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
  </div>
</body>
</html>"""
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to results.csv")
    ap.add_argument("--out", default="backend/report/report.html", help="Where to write the HTML report")
    args = ap.parse_args()
    rows = load_results(args.csv)
    out = render_html(rows, args.out)
    print(f"Wrote {out}")
