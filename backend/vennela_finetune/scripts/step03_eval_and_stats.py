# backend/vennela_finetune/scripts/step03_eval_and_stats.py
import os, re, ast, csv, json, pathlib, sys
from datetime import datetime
from openai import OpenAI

# ----- paths (scoped under backend/vennela_finetune) -----
BASE = pathlib.Path("backend/vennela_finetune")
VAL_DIR = BASE / "data/pt2jax/val"
REPORTS = BASE / "reports/pt2jax"
REPORTS.mkdir(parents=True, exist_ok=True)

client = OpenAI()
BASE_MODEL = "gpt-4o-mini"
FT_MODEL = os.getenv("FT_MODEL", "ft:gpt-4o-mini:vennela:pt2jax-v1")
OUT_CSV = REPORTS / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

def stems():
    return sorted({p.stem.rsplit('_',1)[0] for p in VAL_DIR.glob('*_src.py')})

def read_pair(s):
    return (VAL_DIR/f"{s}_src.py").read_text(), (VAL_DIR/f"{s}_tgt.py").read_text()

def extract_code(t):
    m = re.findall(r"```(?:python)?\n(.*?)```", t, re.S)
    return (m[0] if m else t).strip()

def syntax_ok(t):
    try: ast.parse(t); return 1
    except SyntaxError: return 0

def ask(model, src):
    r = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system","content":"You translate PyTorch to JAX/Flax. Output only Python."},
            {"role":"user","content":src},
        ],
        temperature=0
    )
    return r.choices[0].message.content

def eval_model(model, S):
    rows=[]
    for s in S:
        src,gold = read_pair(s)
        out = extract_code(ask(model, src))
        rows.append({
            "sample": s,
            "model": model,
            "syntax": syntax_ok(out),
            "len_out": len(out),
            "char_overlap": round(len(set(out) & set(gold)) / max(1, len(set(gold))), 3),
        })
    return rows

# ----- run -----
S = stems()
if not S:
    print(f"❌ No validation files found in {VAL_DIR}. Run step01 to build the dataset.")
    sys.exit(1)

print("🔍 Evaluating base model…")
base = eval_model(BASE_MODEL, S)

print("🔍 Evaluating fine-tuned model…")
ft = eval_model(FT_MODEL, S)

# write CSV
fieldnames = list(base[0].keys())
with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    for r in base + ft:
        w.writerow(r)

def summarize(rows):
    n = len(rows)
    return {
        "n": n,
        "syntax_rate": round(sum(r["syntax"] for r in rows)/n, 3),
        "avg_char_overlap": round(sum(r["char_overlap"] for r in rows)/n, 3),
    }

summary = {"base": summarize(base), "ft": summarize(ft)}
(REPORTS / "latest_summary.json").write_text(json.dumps(summary, indent=2))
print("📊 Summary:", json.dumps(summary, indent=2))
print(f"✅ Wrote: {OUT_CSV} and {REPORTS/'latest_summary.json'}")