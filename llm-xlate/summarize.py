# summarize.py
import json
import collections
from pathlib import Path

JSONL = Path("bench/results/runs.jsonl")

if not JSONL.exists():
    raise FileNotFoundError(f"Missing results file: {JSONL}")

rows = [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()]

by_model = collections.defaultdict(list)
for r in rows:
    tag = r["jax_file"].split("_")[-1].split(".")[0]  # e.g., "4omini" or "o3"
    by_model[tag].append(r)

print("=== Summary ===")
for model, arr in by_model.items():
    n = len(arr)
    n_pass = sum(1 for r in arr if r["status"] == "PASS")
    print(f"{model:6} PASS {n_pass}/{n} ({(100*n_pass/n if n else 0):.1f}%)")

fails = [r for r in rows if r["status"] != "PASS"]
if not fails:
    print("\nAll rows PASS ✅")
else:
    print("\nFailures:")
    for r in fails:
        print(f"Row {r['torch_file']} with {r['jax_file']} → FAIL")
