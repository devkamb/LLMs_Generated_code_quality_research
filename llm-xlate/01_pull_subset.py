# 01_pull_subset.py
from pathlib import Path
import pandas as pd
import json

# ----- CONFIG -----
PARQUET_PATH = "level_1-00000-of-00001.parquet"  # change if your file is elsewhere
ROW_START, ROW_END = 21, 40                      # inclusive range in 1-based indexing
OUT_DIR = Path("bench/subset")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Try to load Parquet
print(f"Loading: {PARQUET_PATH}")
df = pd.read_parquet(PARQUET_PATH)
n = len(df)
print(f"Rows: {n}")
print("Columns:", list(df.columns))

# Candidate columns that may contain code
CANDIDATE_FIELDS = [
    "pytorch_code", "code", "py_code", "source_code", "text", "content"
]

def extract_code(row: pd.Series) -> str | None:
    # prefer pytorch_code if present
    for col in CANDIDATE_FIELDS:
        if col in row:
            val = row[col]
            if val is None:
                continue
            # handle dict/list/str
            if isinstance(val, dict):
                for k in ("pytorch_code", "code", "text", "content", "source"):
                    if k in val and isinstance(val[k], str) and val[k].strip():
                        return val[k]
            elif isinstance(val, list):
                s = "\n".join([x for x in val if isinstance(x, str)])
                if s.strip():
                    return s
            elif isinstance(val, str) and val.strip():
                return val
    # last resort: scan all columns for any long-ish string
    for col in row.index:
        val = row[col]
        if isinstance(val, str) and "import torch" in val:
            return val
    return None

# Convert 1-based [21..40] to 0-based slice [20..40)
lo = ROW_START - 1
hi = ROW_END

saved = 0
skipped = []
for idx in range(lo, min(hi, n)):
    row = df.iloc[idx]
    code = extract_code(row)
    fname = OUT_DIR / f"row_{idx+1:03}.py"
    if code and code.strip():
        header = f"# Extracted from row {idx+1}\n"
        fname.write_text(header + code)
        saved += 1
        print(f"✅ wrote {fname}")
    else:
        skipped.append(idx+1)
        print(f"⚠️  row {idx+1} had no usable code; skipped.")

# Save a tiny manifest to help later
manifest = {
    "parquet_path": PARQUET_PATH,
    "total_rows": n,
    "range_written": [ROW_START, ROW_END],
    "saved_count": saved,
    "skipped_rows": skipped,
    "columns": list(df.columns),
}
(OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
print("\nDone.")
print(json.dumps(manifest, indent=2))
