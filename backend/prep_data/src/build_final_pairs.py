# src/build_final_pairs.py

import json
import argparse
from pathlib import Path


def load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main():
    ap = argparse.ArgumentParser(description="Build paired PyTorch↔JAX dataset with metrics.")
    ap.add_argument("--run_dir", required=True, help="One run dir under results/runs/...")
    ap.add_argument("--pytorch_dir", default="data/pytorch_samples", help="Dir with harvested PyTorch snippets")
    ap.add_argument("--jax_dir", default="data/jax_outputs", help="Dir with JAX outputs for this run")
    ap.add_argument("--out", default="data/final_pairs.jsonl", help="Output JSONL path")
    ap.add_argument("--min_aqs", type=float, default=0.0, help="Minimum AQS threshold")
    ap.add_argument("--require_success", action="store_true", help="Keep only status == 'success'")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    pyt_dir = Path(args.pytorch_dir)
    jax_dir = Path(args.jax_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    run_results = load_json(run_dir / "run_results.json") or []
    struct = load_json(run_dir / "structure_scores.json") or []
    ice = load_json(run_dir / "ice_scores.json") or []
    per_file = load_json(run_dir / "metrics_per_file.json") or []

    struct_by_file = {d["file"]: d for d in struct}
    ice_by_file = {d["file"]: d for d in ice}
    metrics_by_file = {d["file"]: d for d in per_file}

    # try to extract level from run_dir name (e.g., ..._level_1_gpt41_strict_final_n100)
    level = None
    for token in run_dir.name.split("_"):
        if token.startswith("level_"):
            level = token
            break

    kept = 0
    with out_path.open("w", encoding="utf-8") as f_out:
        for rr in run_results:
            fname = rr["file"]  # e.g. kb_level_1_0033_jax.py

            if args.require_success and rr.get("status") != "success":
                continue

            m = metrics_by_file.get(fname)
            if m is None:
                continue

            # choose whichever AQS field you’re using; adjust if your key name differs
            aqs = m.get("aqs_ice") or m.get("aqs") or 0.0
            if aqs < args.min_aqs:
                continue

            # map JAX filename → PyTorch filename
            base = fname.replace("_jax.py", ".py")
            pyt_path = pyt_dir / base
            jax_path = jax_dir / fname

            if not pyt_path.exists() or not jax_path.exists():
                # skip if the code files aren't there
                continue

            pyt_code = pyt_path.read_text()
            jax_code = jax_path.read_text()

            record = {
                "file": fname,
                "level": level,
                "pytorch_path": str(pyt_path),
                "jax_path": str(jax_path),
                "pytorch_code": pyt_code,
                "jax_code": jax_code,
                "status": rr.get("status"),
                "runtime": rr.get("runtime"),
                "structure": struct_by_file.get(fname, {}),
                "ice": ice_by_file.get(fname, {}),
                "metrics": m,
            }
            f_out.write(json.dumps(record) + "\n")
            kept += 1

    print(f"✅ Wrote {kept} paired rows → {out_path}")


if __name__ == "__main__":
    main()