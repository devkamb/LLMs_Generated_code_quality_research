# summarize_081_100.py
import json, collections
from pathlib import Path

p = Path("bench/results/runs_081_100.jsonl")
rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

print("=== Summary 081–100 ===")
by_status = collections.Counter(r["status"] for r in rows)
for s in ["PASS","EXPECTED_FAIL","BUG","ERROR"]:
    if by_status[s]:
        print(f"{s:13}: {by_status[s]}")

by_model = collections.defaultdict(list)
for r in rows:
    by_model[r["model_tag"]].append(r)

print("\nBy model:")
for model, arr in by_model.items():
    counts = collections.Counter(r["status"] for r in arr)
    total = len(arr)
    print(f"  {model:6}  PASS {counts['PASS']}/{total} | EXP {counts['EXPECTED_FAIL']} | BUG {counts['BUG']} | ERR {counts['ERROR']}")

bugs = [r for r in rows if r["status"]=="BUG"]
if bugs:
    print("\nUnexpected failures:")
    for r in bugs:
        print(f"  Row {r['snippet_id']} ({r['model_tag']}): {r.get('status_detail','')}")

exp = [r for r in rows if r["status"]=="EXPECTED_FAIL"]
if exp:
    print("\nExpected mismatches:")
    for r in exp:
        print(f"  Row {r['snippet_id']} ({r['model_tag']}): {', '.join(r.get('tags',[]))}")
