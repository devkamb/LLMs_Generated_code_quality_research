#!/usr/bin/env python
import json
import csv
from pathlib import Path
import argparse


def infer_metadata(stem: str):
    """
    Examples:
      kb_level_1_0009 -> level=1, index=9
      ok_hello        -> level=None, index=None
    """
    parts = stem.split("_")
    level = None
    idx = None

    if len(parts) >= 4 and parts[0] == "kb" and parts[1] == "level":
        try:
            level = int(parts[2])
        except ValueError:
            level = None
        try:
            idx = int(parts[3])
        except ValueError:
            idx = None

    return level, idx


def build_dataset(pytorch_dir: Path,
                  jax_dir: Path,
                  run_results_path: Path,
                  out_jsonl: Path,
                  out_csv: Path):

    # ---- 1. Load eval-only results and collect successful JAX files ----
    if not run_results_path.exists():
        raise FileNotFoundError(f"run_results.json not found at {run_results_path}")

    eval_data = json.loads(run_results_path.read_text())
    success_files = {
        d["file"] for d in eval_data
        if d.get("status") == "success"
    }

    print(f"[info] Loaded {len(eval_data)} eval entries, "
          f"{len(success_files)} files with status=='success'")

    # ---- 2. Iterate PyTorch files, pair with JAX, filter by success ----
    records = []
    missing_jax = []
    skipped_non_kernelbench = 0
    skipped_not_success = 0

    pytorch_files = sorted(pytorch_dir.glob("*.py"))

    if not pytorch_files:
        raise FileNotFoundError(f"No .py files found in {pytorch_dir}")

    for pt_path in pytorch_files:
        stem = pt_path.stem  # e.g., "kb_level_2_0042" or "ok_hello"

        # Only keep proper KernelBench samples (kb_...)
        if not stem.startswith("kb_"):
            skipped_non_kernelbench += 1
            continue

        jax_name = f"{stem}_jax.py"
        jax_path = jax_dir / jax_name

        # Filter by eval success
        if jax_name not in success_files:
            skipped_not_success += 1
            continue

        if not jax_path.exists():
            missing_jax.append(jax_path)
            continue

        pt_code = pt_path.read_text()
        jax_code = jax_path.read_text()

        level, idx = infer_metadata(stem)

        record = {
            "id": stem,
            "pytorch_file": str(pt_path),
            "jax_file": str(jax_path),
            "level": level,
            "index": idx,
            "pytorch_code": pt_code,
            "jax_code": jax_code,
            "model": "gpt-4.1",
            "tag": "gpt41_base_reference"
        }
        records.append(record)

    print(f"[info] Total PyTorch files:        {len(pytorch_files)}")
    print(f"[info] Skipped non-kb_* files:     {skipped_non_kernelbench}")
    print(f"[info] Skipped (not success):      {skipped_not_success}")
    print(f"[info] Paired records in dataset:  {len(records)}")
    if missing_jax:
        print(f"[warn] Missing {len(missing_jax)} JAX files "
              f"(present in success list but file not found).")

    # ---- 3. Ensure output directory exists ----
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # ---- 4. Write JSONL ----
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[ok] Wrote JSONL dataset -> {out_jsonl}")

    # ---- 5. Write CSV ----
    csv_fields = [
        "id",
        "level",
        "index",
        "pytorch_code",
        "jax_code",
        "pytorch_file",
        "jax_file",
        "model",
        "tag",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)

    print(f"[ok] Wrote CSV dataset   -> {out_csv}")


def main():
    parser = argparse.ArgumentParser(
        description="Build paired PyTorch↔JAX reference dataset "
                    "from existing translations and eval-only results."
    )
    parser.add_argument(
        "--pytorch_dir",
        type=Path,
        default=Path("..") / "data" / "pytorch_samples",
        help="Directory containing PyTorch .py files"
    )
    parser.add_argument(
        "--jax_dir",
        type=Path,
        default=Path("data") / "jax_outputs",
        help="Directory containing JAX .py files"
    )
    parser.add_argument(
        "--run_results",
        type=Path,
        default=Path("results/runs/2025-11-18_evalonly_gpt41_base_full/run_results.json"),
        help="Eval-only run_results.json with status for each JAX file"
    )
    parser.add_argument(
        "--out_jsonl",
        type=Path,
        default=Path("data/reference/kernelbench_gpt41_base_reference.jsonl"),
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=Path("data/reference/kernelbench_gpt41_base_reference.csv"),
        help="Output CSV file path"
    )

    args = parser.parse_args()

    build_dataset(
        pytorch_dir=args.pytorch_dir,
        jax_dir=args.jax_dir,
        run_results_path=args.run_results,
        out_jsonl=args.out_jsonl,
        out_csv=args.out_csv,
    )


if __name__ == "__main__":
    main()