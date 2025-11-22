#!/usr/bin/env python
import argparse
import json
from pathlib import Path


def _load_json(path: Path):
    return json.loads(path.read_text())


def build_dataset(run_dir: Path, out: Path, min_struct: float = 0.0):
    run_dir = run_dir.resolve()
    out = out.resolve()

    base_path = run_dir / "run_results.json"
    if not base_path.exists():
        raise FileNotFoundError(f"No run_results.json in {run_dir}")

    base = _load_json(base_path)  # list of dicts

    # Optional structure scores
    struct_path = run_dir / "structure_scores.json"
    struct_map = {}
    if struct_path.exists():
        raw = _load_json(struct_path)
        # Expect either list[dict] or dict[file -> score]
        if isinstance(raw, dict):
            struct_map = raw
        else:
            for row in raw:
                fname = row.get("file") or row.get("name")
                if fname is None:
                    continue
                struct_map[fname] = row.get(
                    "structure_score", row.get("score", 1.0)
                )

    # Where the actual code lives
    pytorch_dir = (run_dir.parent.parent / "data" / "pytorch_samples").resolve()
    jax_dir = (run_dir.parent.parent / "data" / "jax_outputs").resolve()

    if not pytorch_dir.exists():
        raise FileNotFoundError(f"Missing pytorch_samples dir: {pytorch_dir}")
    if not jax_dir.exists():
        raise FileNotFoundError(f"Missing jax_outputs dir: {jax_dir}")

    out.parent.mkdir(parents=True, exist_ok=True)

    kept = 0
    with out.open("w", encoding="utf-8") as f:
        for row in base:
            fname = row.get("file")
            if not fname:
                continue

            # 1) must have executed successfully
            if row.get("status") != "success":
                continue
            if row.get("error"):
                continue

            # 2) structural score filter (if available)
            sscore = struct_map.get(fname, 1.0)
            if sscore < min_struct:
                continue

            # 3) load code
            jax_path = jax_dir / fname
            # KernelBench naming: kb_level_2_0001_jax.py -> kb_level_2_0001.py
            pt_name = fname.replace("_jax.py", ".py")
            pt_path = pytorch_dir / pt_name

            try:
                pytorch_code = pt_path.read_text()
                jax_code = jax_path.read_text()
            except FileNotFoundError:
                # if either side is missing, skip
                continue

            # Optional: infer level from filename or run_dir name
            if "level_1" in fname:
                level = "level_1"
            elif "level_2" in fname:
                level = "level_2"
            elif "level_3" in fname:
                level = "level_3"
            elif "level_4" in fname:
                level = "level_4"
            else:
                # fallback from run_dir name
                level = next(
                    (p for p in ["level_1", "level_2", "level_3", "level_4"]
                     if p in run_dir.name),
                    "unknown",
                )

            record = {
                "id": fname.replace(".py", ""),
                "file": fname,
                "level": level,
                "pytorch": pytorch_code,
                "jax": jax_code,
                "runtime": row.get("runtime"),
                "aqs": row.get("AQS"),
                "structure_score": float(sscore),
            }
            f.write(json.dumps(record) + "\n")
            kept += 1

    print(f"✔ wrote {kept} trusted samples → {out}")


def main():
    ap = argparse.ArgumentParser(
        description="Build a trusted PyTorch↔JAX reference dataset "
                    "from a single KernelBench run folder."
    )
    ap.add_argument(
        "--run_dir",
        required=True,
        help="Path to a run folder (contains run_results.json, structure_scores.json)",
    )
    ap.add_argument(
        "--out",
        required=True,
        help="Where to write the jsonl reference dataset",
    )
    ap.add_argument(
        "--min_struct",
        type=float,
        default=0.0,
        help="Minimum structure_score to accept (0.0–1.0). "
             "Set 0.0 to ignore structure scores.",
    )
    args = ap.parse_args()
    build_dataset(Path(args.run_dir), Path(args.out), args.min_struct)


if __name__ == "__main__":
    main()