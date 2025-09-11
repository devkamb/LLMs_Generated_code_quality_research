import json, pandas as pd
from pathlib import Path

JSONL = Path("bench/results/runs_081_100.jsonl")
CSV   = Path("bench/results/runs_081_100.csv")
PARQ  = Path("bench/results/runs_081_100.parquet")

rows = [json.loads(l) for l in JSONL.read_text().splitlines() if l.strip()]
df = pd.DataFrame(rows)
df.to_csv(CSV, index=False)
df.to_parquet(PARQ, index=False)
print("Wrote:", CSV, "and", PARQ)
