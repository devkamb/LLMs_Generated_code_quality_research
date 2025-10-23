from datasets import load_dataset
from collections import Counter
import itertools

SPLIT = "level_1"  # try level_1 first
ds = load_dataset("ScalingIntelligence/KernelBench", split=SPLIT)

print("Columns:", list(ds.features))
print("Sample[0] keys:", ds[0].keys())

# peek a few rows
for i in range(min(3, len(ds))):
    row = ds[i]
    print(f"\nRow {i}:")
    for k in row:
        v = row[k]
        if isinstance(v, str) and len(v) > 120:
            v = v[:120].replace("\n"," ") + " ... "
        print(f"  {k}: {v}")

# count any possible 'framework-like' fields
cands = [k for k in ds.features if "frame" in k.lower()]
for k in cands or []:
    print(f"\nUnique values in column '{k}':")
    print(Counter(ds[k]).most_common(20))

# crude code-based detection counts
def detect_from_code(code: str) -> str:
    s = (code or "").lower()
    if "import jax" in s or "jax.numpy" in s or "flax.linen" in s:
        return "jax"
    if "import torch" in s or "torch." in s:
        return "pytorch"
    return "unknown"

print("\nHeuristic framework detection from 'code':")
print(Counter(detect_from_code(r.get("code","")) for r in ds).most_common())