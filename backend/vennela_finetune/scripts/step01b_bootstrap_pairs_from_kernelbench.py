import os, json, time, random, re, pathlib, sys
from collections import defaultdict, Counter
from datasets import load_dataset
from openai import OpenAI

BASE = pathlib.Path("backend/vennela_finetune")
DATA = BASE / "data/pt2jax"
TRAIN_DIR = DATA / "train"
VAL_DIR   = DATA / "val"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["level_1","level_2","level_3","level_4"]   # mine all levels
MAX_EX = 100                                         # cap total examples (good for demo)
VAL_MIN = 16
VAL_RATIO = 0.2
BOOTSTRAP_MODEL = os.getenv("BOOTSTRAP_MODEL","gpt-4o-mini")
client = OpenAI()

SYSTEM = (
  "You are a precise code translator. Convert PyTorch code to JAX/Flax (linen). "
  "Keep tensor shapes/semantics identical. Output only runnable Python code with imports."
)

def slug(s: str) -> str:
    s = (s or "func").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")[:60] or "func"

def detect_torch(code: str) -> bool:
    s = (code or "").lower()
    return ("import torch" in s) or ("torch." in s)

def translate_to_jax(pt_code: str) -> str:
    # single-shot, temperature 0 for determinism
    r = client.chat.completions.create(
        model=BOOTSTRAP_MODEL,
        messages=[
            {"role":"system","content":SYSTEM},
            {"role":"user","content":pt_code}
        ],
        temperature=0
    )
    txt = r.choices[0].message.content or ""
    # extract fenced code if present
    m = re.findall(r"```(?:python)?\n(.*?)```", txt, flags=re.S)
    return (m[0] if m else txt).strip()

def gather_pytorch_sources():
    items = []
    for split in SPLITS:
        ds = load_dataset("ScalingIntelligence/KernelBench", split=split)
        cols = set(ds.features.keys())
        code_col = next((c for c in ["code","impl","implementation","source"] if c in cols), None)
        name_col = next((c for c in ["function_name","name","id","kernel_name","problem_id"] if c in cols), None)
        if not code_col:
            print(f"❌ No code column in {split}; columns={cols}")
            continue
        for idx, ex in enumerate(ds):
            name = ex.get(name_col) if name_col else f"fn_{split}_{idx:05d}"
            code = ex.get(code_col) or ""
            if detect_torch(code):
                items.append((f"{split}:{name}", code))
    # de-dup by code text to avoid near duplicates
    uniq = {}
    for nm, code in items:
        key = hash(code)
        if key not in uniq:
            uniq[key] = (nm, code)
    cand = list(uniq.values())
    random.shuffle(cand)
    return cand[:MAX_EX]

def write_pair(stem_dir: pathlib.Path, idx: int, name: str, pt: str, jx: str):
    stem = f"{idx:03d}_{slug(name)}"
    (stem_dir / f"{stem}_src.py").write_text(pt, encoding="utf-8")
    (stem_dir / f"{stem}_tgt.py").write_text(jx, encoding="utf-8")
    return stem

def build_jsonl(split_dir: pathlib.Path, split_jsonl: pathlib.Path):
    lines = 0
    with open(split_jsonl, "w", encoding="utf-8") as jf:
        for src in sorted(split_dir.glob("*_src.py")):
            stem = src.stem[:-4]  # drop "_src"
            tgt = split_dir / f"{stem}_tgt.py"
            if not tgt.exists(): 
                continue
            rec = {
              "messages":[
                {"role":"system","content": SYSTEM},
                {"role":"user","content": src.read_text()},
                {"role":"assistant","content": tgt.read_text()}
              ]
            }
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lines += 1
    return lines

def main():
    print("📥 Mining PyTorch kernels from KernelBench…")
    items = gather_pytorch_sources()
    if not items:
        print("❌ Found no PyTorch sources in KernelBench. Aborting.")
        sys.exit(1)
    print(f"Found {len(items)} unique PyTorch kernels. Translating to JAX with {BOOTSTRAP_MODEL}…")

    gen_pairs = []
    for i, (name, pt) in enumerate(items, 1):
        jx = translate_to_jax(pt)
        # quick sanity: must look like JAX
        if "import jax" not in jx.lower() and "jax.numpy" not in jx.lower():
            # retry once with a stronger hint
            r = client.chat.completions.create(
                model=BOOTSTRAP_MODEL,
                messages=[
                    {"role":"system","content":SYSTEM + " Ensure you import jax.numpy as jnp and flax.linen as nn."},
                    {"role":"user","content":pt}
                ],
                temperature=0
            )
            txt = r.choices[0].message.content or ""
            m = re.findall(r"```(?:python)?\n(.*?)```", txt, flags=re.S)
            jx = (m[0] if m else txt).strip()
        gen_pairs.append((name, pt, jx))
        # gentle pacing to avoid rate limits
        time.sleep(0.25)

    # split
    val_sz = max(VAL_MIN, int(len(gen_pairs)*VAL_RATIO))
    train_pairs, val_pairs = gen_pairs[:-val_sz], gen_pairs[-val_sz:]

    # write files
    for i,(name,pt,jx) in enumerate(train_pairs):
        write_pair(TRAIN_DIR, i, name, pt, jx)
    for i,(name,pt,jx) in enumerate(val_pairs):
        write_pair(VAL_DIR, i, name, pt, jx)

    n_train = build_jsonl(TRAIN_DIR, DATA/"train.jsonl")
    n_val   = build_jsonl(VAL_DIR,   DATA/"val.jsonl")

    print(f"✅ Wrote {n_train} train lines → {DATA/'train.jsonl'}")
    print(f"✅ Wrote {n_val}   val   lines → {DATA/'val.jsonl'}")
    print("Train src count:", len(list(TRAIN_DIR.glob('*_src.py'))))
    print("Val   src count:", len(list(VAL_DIR.glob('*_src.py'))))

if __name__ == "__main__":
    main()