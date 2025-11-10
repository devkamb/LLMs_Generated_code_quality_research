import os
import json
import argparse
from runcode import run_code

def _extract_code_block(text: str) -> str:
    """Return plain code from a chat response with or without ``` fences."""
    t = text.strip()
    if "```" not in t:
        return t
    parts = t.split("```")
    # prefer the largest fenced block (often the code)
    blocks = [p for p in parts if p.strip()]
    code = max(blocks, key=len)
    # drop a leading language tag if present
    lines = code.splitlines()
    if lines and lines[0].strip().lower().startswith(("python", "py")):
        lines = lines[1:]
    return "\n".join(lines).strip()
# ---------- KernelBench harvest ----------
def harvest_kernelbench(out_dir="../data/pytorch_samples", limit=25, split="train"):
    """
    Downloads a small slice of KernelBench and writes PyTorch samples to files.
    Each file is a minimal, runnable .py snippet if possible; otherwise we still store it.
    """
    from datasets import load_dataset
    from tqdm import tqdm

    ds = load_dataset("ScalingIntelligence/KernelBench", split=split)
    os.makedirs(out_dir, exist_ok=True)

    n = min(limit, len(ds))
    kept = 0
    for i in tqdm(range(n), desc="Harvesting KernelBench"):
        row = ds[i]
        code = row.get("code") or row.get("pytorch") or row.get("text") or ""
        if not isinstance(code, str) or not code.strip():
            continue
        fname = f"kb_{split}_{i:04d}.py"
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            f.write(code)
        kept += 1

    print(f"✅ wrote {kept} PyTorch samples → {out_dir}")


# ---------- LLM translation ----------
def translate_pytorch_to_jax(
    in_dir="../data/pytorch_samples",
    out_dir="../data/jax_outputs",
    model_env="TRANSLATE_MODEL",
    temperature=0,
):
    """
    Reads .py files from in_dir, calls OpenAI to translate to JAX, writes to out_dir.
    Set export TRANSLATE_MODEL=gpt-4o or gpt-4o-mini, and OPENAI_API_KEY.
    """
    from openai import OpenAI
    from tqdm import tqdm

    model = os.getenv(model_env, "gpt-4o-mini")
    client = OpenAI()
    os.makedirs(out_dir, exist_ok=True)

    files = [f for f in os.listdir(in_dir) if f.endswith(".py")]
    for f in tqdm(files, desc="Translating to JAX"):
        src_path = os.path.join(in_dir, f)
        with open(src_path, "r", encoding="utf-8") as rf:
            src = rf.read()

        system = (
            "You convert PyTorch code into JAX/Flax. "
            "Preserve logic and tensor shapes. Use jax.numpy as jnp. "
            "Avoid GPU-only dependencies; target CPU. Return ONLY code, no explanations."
        )

        # Use a plain triple-quoted string with no Markdown fences/backticks
        user = f"""Convert the following PyTorch code to JAX/Flax.

Constraints:
- Preserve logic and tensor shapes.
- Use JAX/Flax idioms (e.g., jax.numpy as jnp).
- Avoid GPU-only dependencies; target CPU.
- Return ONLY the JAX/Flax code (no comments or explanations).

[PyTorch]
{src}
"""

        resp = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )

        text = resp.choices[0].message.content or ""
        text = _extract_code_block(text)
        out_path = os.path.join(out_dir, f.replace(".py", "_jax.py"))
        with open(out_path, "w", encoding="utf-8") as wf:
            wf.write(text)
       
    print(f"✅ wrote JAX translations → {out_dir}")

def sanitize_folder(folder="../data/jax_outputs"):
    """Remove leading ``` fences in-place for all .py files."""
    import re, os
    changed = 0
    for fname in os.listdir(folder):
        if not fname.endswith(".py"): 
            continue
        path = os.path.join(folder, fname)
        with open(path, "r", encoding="utf-8") as f:
            txt = f.read()
        cleaned = _extract_code_block(txt)
        if cleaned != txt:
            with open(path, "w", encoding="utf-8") as f:
                f.write(cleaned)
            changed += 1
    print(f"✅ sanitized {changed} files in {folder}")

# ---------- Execute a directory ----------
def evaluate_directory(folder, output_file="../results/run_results.json"):
    results = []
    files = [fname for fname in os.listdir(folder) if fname.endswith(".py")]
    for fname in files:
        fpath = os.path.join(folder, fname)
        res = run_code(fpath)
        results.append(res)
        print(f"• {fname}: {res['status']} ({res['runtime']}s)")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved {len(results)} results → {output_file}")


# ---------- CLI ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AutoEval: harvest / translate / run")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # harvest
    p1 = sub.add_parser("harvest", help="Download a small slice of KernelBench")
    p1.add_argument("--limit", type=int, default=25)
    p1.add_argument("--split", type=str, default="train")

    # translate
    p2 = sub.add_parser("translate", help="Translate PyTorch samples to JAX with LLM")
    p2.add_argument("--in_dir", default="../data/pytorch_samples")
    p2.add_argument("--out_dir", default="../data/jax_outputs")

    # run
    p3 = sub.add_parser("run", help="Execute a folder of .py files")
    p3.add_argument("--folder", default="../data/jax_outputs")
    p3.add_argument("--out", default="../results/run_results.json")

    p4 = sub.add_parser("sanitize", help="Strip ``` fences in-place from JAX outputs")
    p4.add_argument("--folder", default="../data/jax_outputs")

    args = ap.parse_args()

    if args.cmd == "harvest":
        harvest_kernelbench(limit=args.limit, split=args.split)
    elif args.cmd == "translate":
        translate_pytorch_to_jax(in_dir=args.in_dir, out_dir=args.out_dir)
    elif args.cmd == "run":
        evaluate_directory(args.folder, args.out)
    elif args.cmd == "sanitize":
        sanitize_folder(args.folder)