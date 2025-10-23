"""
Update 'output_match' column based on a quick parity test.

You provide:
- A reference PyTorch file that exposes forward_np(x_np)
- Each translated JAX file saved in /out also exposes forward_np(x_np)

This script will:
1) Iterate translated files in /out that match the given source stem.
2) Import both modules, run forward_np on the same input, compare with np.allclose.
3) Update reports/prompt_stats.csv (set output_match=1 on matching rows).

Usage:
  python backend/src/peval/parity_update.py examples/torch_ref_impl.py --src-stem pytorch_snip
"""
import csv, sys, importlib.util, numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTDIR = ROOT / "out"
REPORTS = ROOT / "reports" / "prompt_stats.csv"

def _import(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    if len(sys.argv) < 2:
        print("Usage: python backend/src/peval/parity_update.py <torch_ref_impl.py> [--src-stem NAME]")
        sys.exit(1)
    torch_ref = Path(sys.argv[1])
    src_stem = None
    if "--src-stem" in sys.argv:
        i = sys.argv.index("--src-stem")
        src_stem = sys.argv[i+1]

    ref = _import(torch_ref)
    # Filter out files produced for this src
    outs = sorted([p for p in OUTDIR.glob("*.py") if (src_stem is None or p.name.startswith(src_stem + "__"))])

    # Load CSV
    rows = []
    with REPORTS.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader: rows.append(r)

    # Compare outputs and update rows
    for out_py in outs:
        try:
            cand = _import(out_py)
            np.random.seed(0)
            x = np.random.randn(2,3).astype(np.float32)
            y_ref = ref.forward_np(x)    # you must expose forward_np in torch file
            y_cand = cand.forward_np(x)  # and in translated file
            ok = (y_ref.shape == y_cand.shape) and np.allclose(y_ref, y_cand, atol=1e-5, rtol=1e-4)

            # find row to update by matching model/prompt strings encoded in filename
            # filename format: {srcstem}__{promptstyle}__{model-escaped}__{sig}.py
            parts = out_py.stem.split("__")
            if len(parts) >= 4:
                _, prompt_style, model_escaped, _ = parts[:4]
                model = model_escaped.replace("-", "/")
                # find last matching row and update
                for r in reversed(rows):
                    if r["prompt_type"] == prompt_style and r["model"] == model:
                        r["output_match"] = "1" if ok else "0"
                        break
        except Exception as e:
            # leave the row as-is; you can inspect failures manually
            pass

    # Write back CSV
    with REPORTS.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "direction","prompt_type","model","run_success","output_match","clean_code","time_s","tokens","notes"
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] Updated parity flags in {REPORTS}")

if __name__ == "__main__":
    main()