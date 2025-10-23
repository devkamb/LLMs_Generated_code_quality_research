from datasets import load_dataset
from collections import defaultdict, Counter
import pathlib, json, random, re, sys

BASE = pathlib.Path("backend/vennela_finetune")
DATA = BASE / "data/pt2jax"
TRAIN_DIR = DATA / "train"
VAL_DIR   = DATA / "val"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
VAL_DIR.mkdir(parents=True, exist_ok=True)

SPLITS    = ["level_1", "level_2", "level_3", "level_4"]  # ← use ALL levels
MAX_EX    = 300                                           # cap total pairs
VAL_MIN   = 16
VAL_RATIO = 0.2
SYSTEM    = "You translate PyTorch to JAX/Flax. Output only runnable Python."

def slug(s: str) -> str:
    s = (s or "func").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")[:60] or "func"

def detect_from_code(code: str) -> str:
    s = (code or "").lower()
    if "import jax" in s or "jax.numpy" in s or "flax.linen" in s:
        return "jax"
    if "import torch" in s or "torch." in s:
        return "pytorch"
    return ""

print(f"📥 Loading KernelBench splits: {SPLITS}")
groups = defaultdict(dict)   # name -> {"pytorch": code, "jax": code}
fw_seen = Counter()
name_col, code_col = None, None

for split in SPLITS:
    ds = load_dataset("ScalingIntelligence/KernelBench", split=split)
    cols = set(ds.features.keys())
    if code_col is None:
        code_col = next((c for c in ["code","impl","implementation","source"] if c in cols), None)
        if not code_col:
            print("❌ Could not find a code column. Columns:", cols); sys.exit(1)
    if name_col is None:
        name_col = next((c for c in ["function_name","name","id","kernel_name","problem_id"] if c in cols), None)
        if not name_col:
            name_col = "idx"  # fallback later

    for idx, ex in enumerate(ds):
        name = ex.get(name_col) if name_col != "idx" else f"fn_{split}_{idx:05d}"
        code = ex.get(code_col) or ""
        fw = detect_from_code(code)
        fw_seen[fw or "unknown"] += 1
        if fw:
            # only keep first seen per framework/name
            groups[name].setdefault(fw, code)

print("Framework detection:", dict(fw_seen))

pairs = [(fn, m["pytorch"], m["jax"]) for fn, m in groups.items() if "pytorch" in m and "jax" in m]

if not pairs:
    print("❌ Still no PyTorch↔JAX pairs after merging all levels.")
    print("Inspect with: python backend/vennela_finetune/scripts/inspect_kernelbench.py")
    sys.exit(1)

random.shuffle(pairs)
pairs = pairs[:MAX_EX]
print(f"✅ Found {len(pairs)} pairs across levels")

val_size = max(VAL_MIN, int(len(pairs) * VAL_RATIO))
train_pairs, val_pairs = pairs[:-val_size], pairs[-val_size:]

def dump_split(split_pairs, split_dir, jsonl_path):
    lines = 0
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for i, (name, pt, jx) in enumerate(split_pairs):
            stem = f"{i:03d}_{slug(name)}"
            (split_dir / f"{stem}_src.py").write_text(pt, encoding="utf-8")
            (split_dir / f"{stem}_tgt.py").write_text(jx, encoding="utf-8")
            rec = {"messages":[
                {"role":"system","content": SYSTEM},
                {"role":"user","content": pt},
                {"role":"assistant","content": jx}
            ]}
            jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lines += 1
    print(f"✍️  Wrote {lines} → {jsonl_path}")
    return lines

n_train = dump_split(train_pairs, TRAIN_DIR, DATA / "train.jsonl")
n_val   = dump_split(val_pairs,   VAL_DIR,   DATA / "val.jsonl")

print("🎯 Done. Train src:", len(list(TRAIN_DIR.glob("*_src.py"))),
      "Val src:", len(list(VAL_DIR.glob("*_src.py"))))

if n_train == 0 or n_val == 0:
    print("❌ Empty train/val JSONL — aborting."); sys.exit(1)