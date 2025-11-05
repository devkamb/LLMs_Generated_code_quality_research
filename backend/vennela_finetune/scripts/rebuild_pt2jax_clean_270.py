#!/usr/bin/env python3
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root
OUT = ROOT / "backend/vennela_finetune/data/pt2jax_clean_270.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

def looks_pt(code: str) -> bool:
    s = code.lower()
    return ("import torch" in s) or (" torch." in s)

def looks_jax(code: str) -> bool:
    s = code.lower()
    return ("import jax" in s) and ("import jax.numpy as jnp" in s)

def extract_pairs_from_jsonl(p: Path):
    pairs = []
    for line in p.read_text().splitlines():
        try:
            obj = json.loads(line)
        except Exception:
            continue
        msgs = obj.get("messages") or []
        if len(msgs) < 3:
            continue
        # Expect: system, user (pt), assistant (jax)
        user = msgs[1].get("content", "")
        asst = msgs[2].get("content", "")
        if looks_pt(user) and looks_jax(asst):
            pairs.append({"pt": user, "jax": asst})
    return pairs

def main():
    candidates = list(ROOT.rglob("*.jsonl"))
    total = []
    for f in candidates:
        # only scan reasonable sizes
        if f.stat().st_size > 50_000_000:  # 50 MB guard
            continue
        try:
            pairs = extract_pairs_from_jsonl(f)
        except Exception:
            pairs = []
        if pairs:
            print(f"found {len(pairs)} pairs in {f}")
            total.extend(pairs)
    if not total:
        raise SystemExit("No PT→JAX pairs found. Do you still have the SFT train/val JSONL in the repo?")
    # keep first ~270 if there are more
    total = total[:270]
    OUT.write_text(json.dumps(total, indent=2))
    print(f"Wrote {len(total)} pairs → {OUT}")

if __name__ == "__main__":
    main()