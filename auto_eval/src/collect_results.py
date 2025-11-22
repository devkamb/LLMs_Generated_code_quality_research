# src/collect_results.py
#
# Harvest a slice of KernelBench, translate with strict translator, then run JAX files.

import os
import json
import argparse
from pathlib import Path
from typing import List

from datasets import load_dataset
from tqdm import tqdm

from runcode import run_code
from translator_gpt41_strict import batch_translate_dir


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


# ---------- Harvest ----------

def harvest_kernelbench(split: str, limit: int, out_dir: Path) -> List[str]:
    """
    Download a slice of KernelBench and write PyTorch samples to out_dir.
    Returns the list of written filenames.
    """
    ds = load_dataset("ScalingIntelligence/KernelBench", split=split)
    out_dir.mkdir(parents=True, exist_ok=True)

    n = min(limit, len(ds))
    written: List[str] = []

    for i in tqdm(range(n), desc="Harvesting KernelBench"):
        row = ds[i]
        code = (
            row.get("code")
            or row.get("pytorch")
            or row.get("text")
            or ""
        )
        if not isinstance(code, str) or not code.strip():
            continue

        fname = f"kb_{split}_{i:04d}.py"
        (out_dir / fname).write_text(code, encoding="utf-8")
        written.append(fname)

    print(f"✅ wrote {len(written)} PyTorch samples → {out_dir}")
    return written


# ---------- Translate ----------

def translate_kernelbench(
    in_dir: Path,
    out_dir: Path,
    *,
    temperature: float = 0.0,
) -> None:
    """
    Translate all PyTorch *.py files in in_dir to *_jax.py in out_dir
    using the strict translator.
    """
    files = sorted(f.name for f in in_dir.glob("*.py"))
    if not files:
        print(f"⚠️  no .py files found in {in_dir}")
        return

    batch_translate_dir(
        str(in_dir),
        str(out_dir),
        temperature=temperature,
        progress_files=files,
    )


# ---------- Run ----------

def run_folder(folder: Path, out_json: Path) -> None:
    """
    Execute each *.py file in `folder` and write results to out_json.
    """
    folder = folder.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in folder.glob("*.py"))
    results = []

    for path in tqdm(files, desc="Running JAX files"):
        res = run_code(str(path))
        res["file"] = path.name
        results.append(res)
        print(f"• {path.name}: {res['status']} ({res['runtime']}s)")

    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"💾 Saved {len(results)} run results → {out_json}")


# ---------- CLI ----------

def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest / translate / run KernelBench")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # harvest
    p_h = sub.add_parser("harvest", help="Download a small slice of KernelBench")
    p_h.add_argument("--split", required=True, help="level_1 | level_2 | level_3 | level_4")
    p_h.add_argument("--limit", type=int, default=25)
    p_h.add_argument(
        "--out_dir",
        type=str,
        default=str(DATA_DIR / "pytorch_samples"),
    )

    # translate
    p_t = sub.add_parser("translate", help="Translate PyTorch samples to JAX (strict)")
    p_t.add_argument(
        "--in_dir",
        type=str,
        default=str(DATA_DIR / "pytorch_samples"),
    )
    p_t.add_argument(
        "--out_dir",
        type=str,
        default=str(DATA_DIR / "jax_outputs"),
    )
    p_t.add_argument("--temperature", type=float, default=0.0)

    # run
    p_r = sub.add_parser("run", help="Execute a folder of JAX files")
    p_r.add_argument(
        "--folder",
        type=str,
        default=str(DATA_DIR / "jax_outputs"),
    )
    p_r.add_argument(
        "--out",
        type=str,
        default=str(RESULTS_DIR / "run_results.json"),
    )

    args = ap.parse_args()

    if args.cmd == "harvest":
        harvest_kernelbench(
            split=args.split,
            limit=args.limit,
            out_dir=Path(args.out_dir),
        )
    elif args.cmd == "translate":
        translate_kernelbench(
            in_dir=Path(args.in_dir),
            out_dir=Path(args.out_dir),
            temperature=args.temperature,
        )
    elif args.cmd == "run":
        run_folder(
            folder=Path(args.folder),
            out_json=Path(args.out),
        )
    else:
        raise SystemExit(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()