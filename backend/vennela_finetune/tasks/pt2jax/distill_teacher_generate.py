#!/usr/bin/env python3
import os, json, time, argparse, math
from pathlib import Path
from typing import List, Dict
from openai import OpenAI

# --- config ---
TEACHER_MODEL = os.environ.get("TEACHER_MODEL", "gpt-4o")   # robust teacher
SYSTEM_PROMPT = (
    "You are a precise code translator. Convert PyTorch code to idiomatic JAX "
    "using `jax` and `jax.numpy as jnp`. Avoid torch; keep function names and "
    "signatures when possible. Include minimal imports only."
)

def load_dataset(p: Path) -> List[Dict]:
    # expected: list[{"pytorch": "...", "jax": "..."}] OR KernelBench-like
    data = json.loads(p.read_text())
    # normalize into a single field "pt"
    out = []
    for row in data:
        if "pytorch" in row:
            pt = row["pytorch"]
        elif "pt" in row:
            pt = row["pt"]
        elif "source" in row:
            pt = row["source"]
        else:
            continue
        out.append({"pt": pt, **row})
    return out

def quick_filter(jax_code: str) -> bool:
    s = jax_code.lower()
    if "import torch" in s or " torch." in s:
        return False
    if "import jax" not in s or "import jax.numpy as jnp" not in s:
        return False
    # disallow giant blobs
    if len(jax_code) > 12000:
        return False
    return True

def to_messages(pt_code: str) -> List[Dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": pt_code},
    ]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="path to PT→JAX seed dataset (json)")
    ap.add_argument("--outdir", default="distill_out", help="output dir")
    ap.add_argument("--max", type=int, default=999999, help="cap examples")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    raw_labels_path = outdir / "teacher_raw.jsonl"
    filt_labels_path = outdir / "teacher_filtered.jsonl"

    client = OpenAI()  # uses OPENAI_API_KEY/ORG/PROJECT

    rows = load_dataset(Path(args.input))[: args.max]
    print(f"Loaded {len(rows)} items")

    # --- generate ---
    with raw_labels_path.open("w", encoding="utf-8") as w:
        for i, row in enumerate(rows, 1):
            msgs = to_messages(row["pt"])
            # deterministic for label creation
            resp = client.chat.completions.create(
                model=TEACHER_MODEL,
                messages=msgs,
                temperature=0,
                top_p=1,
            )
            jax = resp.choices[0].message.content or ""
            item = {"pt": row["pt"], "teacher_jax": jax}
            w.write(json.dumps(item) + "\n")
            if i % 20 == 0:
                print(f"generated {i}/{len(rows)}")
            time.sleep(0.05)  # be gentle

    # --- filter ---
    kept = 0
    with raw_labels_path.open("r", encoding="utf-8") as r, \
         filt_labels_path.open("w", encoding="utf-8") as w:
        for line in r:
            obj = json.loads(line)
            if quick_filter(obj["teacher_jax"]):
                kept += 1
                w.write(json.dumps(obj) + "\n")

    print(f"Teacher labels: {raw_labels_path}")
    print(f"Filtered: {filt_labels_path}  (kept {kept} / {len(rows)})")

if __name__ == "__main__":
    main()