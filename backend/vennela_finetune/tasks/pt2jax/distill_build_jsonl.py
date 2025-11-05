#!/usr/bin/env python3
import json, argparse
from pathlib import Path
from random import random

SYS = "You are a code translator that converts PyTorch code to JAX. Use `jax` and `jax.numpy as jnp`."

def wrap_example(pt, jax):
    return {
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": pt},
            {"role": "assistant", "content": jax}
        ]
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_filtered", required=True)
    ap.add_argument("--gold_json", help="optional gold PT→JAX json to mix in")
    ap.add_argument("--gold_mix", type=float, default=0.2)
    ap.add_argument("--out_train", required=True)
    ap.add_argument("--out_val", required=True)
    ap.add_argument("--val_frac", type=float, default=0.1)
    args = ap.parse_args()

    items = []
    # distilled
    for line in Path(args.teacher_filtered).read_text().splitlines():
        obj = json.loads(line)
        items.append(wrap_example(obj["pt"], obj["teacher_jax"]))

    # optional gold (anchoring)
    if args.gold_json:
        gold = json.loads(Path(args.gold_json).read_text())
        for g in gold:
            pt = g.get("pytorch") or g.get("pt") or g.get("source")
            jx = g.get("jax") or g.get("target") or ""
            if pt and jx:
                items.append(wrap_example(pt, jx))

    # split
    train, val = [], []
    from random import random
    for ex in items:
        (val if random() < args.val_frac else train).append(ex)

    Path(args.out_train).write_text("\n".join(json.dumps(x) for x in train))
    Path(args.out_val).write_text("\n".join(json.dumps(x) for x in val))
    print(f"train: {len(train)}  val: {len(val)}")
    print(f"wrote {args.out_train} and {args.out_val}")

if __name__ == "__main__":
    main()
