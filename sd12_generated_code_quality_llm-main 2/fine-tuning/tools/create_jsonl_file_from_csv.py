
#!/usr/bin/env python3
# CSV -> JSONL converter for OpenAI fine-tuning
# Expects CSV headers: prompt,generated_code
# Supports optional train/val split with --val-output and --val-ratio.

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

def read_rows(csv_path):
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        required = {'prompt', 'generated_code'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit(f"[error] CSV must have headers {sorted(required)}; got {reader.fieldnames}")
        for idx, row in enumerate(reader, start=2):
            p = (row.get('prompt') or '').strip()
            g = (row.get('generated_code') or '').strip()
            if not p or not g:
                print(f"[warn] skipping empty/malformed row {idx}")
                continue
            yield {"prompt": p, "generated_code": g}

def to_jsonl_lines(rows):
    for r in rows:
        yield json.dumps({
            "messages": [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["generated_code"]}
            ]
        }, ensure_ascii=False)

def write_jsonl(lines, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for ln in lines:
            out.write(ln + "\n")

def main():
    ap = argparse.ArgumentParser(description="Convert CSV (prompt,generated_code) to JSONL for fine-tuning.")
    ap.add_argument("--input", "-i", required=True, help="Path to CSV input.")
    ap.add_argument("--output", "-o", required=True, help="Path to training JSONL output.")
    ap.add_argument("--val-output", "-vout", default=None, help="Optional validation JSONL output.")
    ap.add_argument("--val-ratio", "-vr", type=float, default=0.0, help="Validation ratio in (0,1).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for split.")
    args = ap.parse_args()

    csv_abs = os.path.abspath(args.input)
    out_abs = os.path.abspath(args.output)
    vout_abs = os.path.abspath(args.val_output) if args.val_output else None

    print(f">> INPUT CSV  : {csv_abs}")
    print(f">> OUTPUT JSL : {out_abs}")
    if vout_abs:
        print(f">> VAL JSL    : {vout_abs} (ratio={args.val_ratio})")

    rows = list(read_rows(csv_abs))
    if not rows:
        raise SystemExit("[error] no usable rows found in CSV")

    if args.val_output and args.val_ratio:
        if not (0.0 < args.val_ratio < 1.0):
            raise SystemExit("[error] --val-ratio must be in (0,1)")
        rnd = random.Random(args.seed)
        rnd.shuffle(rows)
        cut = max(1, int(len(rows) * (1 - args.val_ratio)))
        train, val = rows[:cut], rows[cut:]
        write_jsonl(to_jsonl_lines(train), out_abs)
        write_jsonl(to_jsonl_lines(val), vout_abs)
        print(f"[ok] wrote {len(train)} train lines -> {out_abs}")
        print(f"[ok] wrote {len(val)}  val  lines -> {vout_abs}")
    else:
        write_jsonl(to_jsonl_lines(rows), out_abs)
        print(f"[ok] wrote {len(rows)} lines -> {out_abs}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[fatal] {e}")
        sys.exit(1)
# import csv
# import json

# # === CONFIGURATION ===
# # input_csv = "fine-tuning/data/jax_samples_1-10.csv"     # your source CSV file
# # output_jsonl = "training_data_jax_first_10_samples.jsonl"  # output JSONL file
# # input_csv = "fine-tuning/data/jax_samples_vennela.csv"
# # output_jsonl = "fine-tuning/jsonl/training_data_jax_vennela.jsonl"
# input_csv   = "fine-tuning/data/jax_samples_vennela_v3.csv"
# output_jsonl = "fine-tuning/jsonl/training_data_jax_vennela.jsonl"

# # === CONVERSION ===
# with open(input_csv, newline='', encoding='utf-8') as csvfile, \
#      open(output_jsonl, 'w', encoding='utf-8') as jsonlfile:
    
#     reader = csv.DictReader(csvfile)
#     for row in reader:
#         # Ensure both fields exist
#         if 'prompt' not in row or 'generated_code' not in row:
#             print("⚠️ Missing required columns 'prompt' or 'generated_code'. Skipping row.")
#             continue
        
#         record = {
#             "messages": [
#                 {"role": "user", "content": row['prompt'].strip()},
#                 {"role": "assistant", "content": row['generated_code'].strip()}
#             ]
#         }
#         jsonlfile.write(json.dumps(record, ensure_ascii=False) + "\n")

# print(f"✅ JSONL file successfully created: {output_jsonl}")
