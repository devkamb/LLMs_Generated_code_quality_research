import os, json, argparse, re, shutil
from pathlib import Path
from tqdm import tqdm

# ---- Paths (relative to repo root when you run: python auto_eval/src/autorefine.py)
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE.parent / "data" / "jax_outputs"
RESULTS_DIR = BASE.parent / "results"
FIXES_DIR = RESULTS_DIR / "fixes"
RUN_RESULTS_JSON = RESULTS_DIR / "run_results.json"
SUMMARY_JSON = RESULTS_DIR / "auto_refine_summary.json"

def strip_code_fences(text: str) -> str:
    if not text:
        return ""
    # pull last fenced block if present
    if "```" in text:
        parts = text.split("```")
        # prefer the last block; drop a leading "python" line if present
        block = parts[-2] if len(parts) >= 2 else text
        block = re.sub(r"^\s*python\s*\n", "", block.strip())
        return block.strip()
    return text.strip()

def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")

def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

def load_runs(path: Path):
    if not path.exists():
        return []
    return json.loads(path.read_text())

def pick_targets(mode: str):
    if mode == "all":
        return sorted([p.name for p in DATA_DIR.glob("*.py")])
    # mode == "failed": look into run_results.json
    runs = load_runs(RUN_RESULTS_JSON)
    failed = [r["file"] for r in runs if r.get("status") != "success"]
    return sorted(set(failed))

def refine_one(code: str, client, model: str, temperature: float):
    system = (
        "You are a senior JAX/Flax engineer. "
        "Improve correctness and execution of the given JAX code. "
        "Keep the public API and logic intact. Use jax.numpy as jnp. "
        "Avoid printing extraneous text. Return ONLY the code."
    )
    user = f"""Refactor and fix this JAX code for correctness and safe execution.

```python
{code}
```"""
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role":"system","content":system},
            {"role":"user","content":user},
        ]
    )
    txt = resp.choices[0].message.content or ""
    return strip_code_fences(txt)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_dir", default=str(DATA_DIR), help="Input JAX folder")
    ap.add_argument("--out", dest="out_dir", default=str(FIXES_DIR), help="Output fixes folder")
    ap.add_argument("--summary", default=str(SUMMARY_JSON), help="Summary JSON path")
    ap.add_argument("--mode", choices=["failed","all"], default="failed",
                    help="Refine only failed files or all files")
    ap.add_argument("--model", default=os.getenv("AUTOREFINE_MODEL","gpt-4o-mini"))
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max", type=int, default=10_000_000)
    ap.add_argument("--retry", type=int, default=1)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect targets
    targets = pick_targets(args.mode)
    if not targets:
        # nothing failed? default to refining all so compare has data
        targets = [p.name for p in in_dir.glob("*.py")]

    # OpenAI client
    from openai import OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = OpenAI(api_key=api_key)

    summary = []
    for fname in tqdm(targets, desc="AutoRefine"):
        src_path = in_dir / fname
        if not src_path.exists():
            # if run_results had only names, try to map to *_jax.py
            alt = in_dir / fname.replace(".py","_jax.py")
            src_path = alt if alt.exists() else in_dir / fname
        if not src_path.exists():
            summary.append({"file": fname, "status": "skip_missing"})
            continue

        code = read(src_path)
        refined = ""
        status = "ok"
        try:
            refined = refine_one(code, client, args.model, args.temp)
        except Exception as e:
            status = f"api_error: {type(e).__name__}"
        # if model returned nothing, fall back to original (so evaluation can still run)
        if not refined.strip():
            refined = code
            if status == "ok":
                status = "empty_response_fallback"

        out_path = out_dir / fname  # same name so eval can align by filename
        write(out_path, refined)
        summary.append({"file": fname, "status": status, "out": str(out_path)})

    write(Path(args.summary), json.dumps(summary, indent=2))
    print(f"✅ AutoRefine summary → {args.summary}")
    print(f"📝 Wrote {len([s for s in summary if Path(s['out']).exists()])} files → {out_dir}")

if __name__ == "__main__":
    main()