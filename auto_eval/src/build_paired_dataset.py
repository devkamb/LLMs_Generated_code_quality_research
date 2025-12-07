# src/build_paired_dataset.py

import argparse
import json
import os
import re
from glob import glob
from typing import Any, Dict, List, Optional


def load_json(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r") as f:
        return json.load(f)


def infer_level(run_dir: str) -> Optional[str]:
    """Grab 'level_1'..'level_4' from the run directory name."""
    m = re.search(r"(level_[0-9]+)", os.path.basename(run_dir))
    return m.group(1) if m else None


def infer_prompt_tag(run_dir: str) -> Optional[str]:
    """
    From: 2025-11-23-18h09_level_1_gpt41_strict_full_v2_n100
    → prompt_tag = gpt41_strict_full_v2
    """
    base = os.path.basename(run_dir)
    parts = base.split("_")
    # [timestamp parts] [level] [prompt_tag ...] [nXXX]
    try:
        level_idx = parts.index("level")  # ["2025-11-23-18h09","level","1",...]
    except ValueError:
        # Simpler: find token that matches 'level_[0-9]'
        for i, p in enumerate(parts):
            if p.startswith("level") and (i + 1 < len(parts) and parts[i + 1].isdigit()):
                level_idx = i
                break
        else:
            return None

    # everything after the "level_x" tokens up to the last token (nXXX)
    # example parts: ['2025-11-23-18h09','level','1','gpt41','strict','full','v2','n100']
    # prompt_tag_parts = ['gpt41','strict','full','v2']
    prompt_tag_parts = parts[level_idx + 2 : -1]
    if not prompt_tag_parts:
        return None
    return "_".join(prompt_tag_parts)


def kb_id_from_file(filename: str) -> Optional[str]:
    """
    kb_level_1_0000_jax.py → kb_level_1_0000
    kb_level_2_0042_jax.py → kb_level_2_0042
    """
    if not filename.endswith("_jax.py"):
        return None
    return filename[:-len("_jax.py")]


def build_dataset(
    runs_root: str,
    out_jsonl: str,
    aqs_threshold: float,
    require_success: bool,
) -> None:
    run_dirs = sorted(
        d for d in glob(os.path.join(runs_root, "*")) if os.path.isdir(d)
    )
    print(f"[builder] Found {len(run_dirs)} run directories")

    rows: List[Dict[str, Any]] = []

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)
        print(f"[builder] Scanning: {run_dir}")

        level = infer_level(run_dir)
        prompt_tag = infer_prompt_tag(run_dir)

        metrics_path = os.path.join(run_dir, "metrics_per_file.json")
        metrics: List[Dict[str, Any]] = load_json(metrics_path, [])

        if not metrics:
            print(
                f"[builder]   {run_dir} missing metrics_per_file.json or empty, skipping..."
            )
            continue

        for m in metrics:
            file_name = m.get("file")
            if not file_name:
                continue

            kb_id = kb_id_from_file(file_name)
            if kb_id is None:
                # not a standard KB JAX file
                continue

            success = bool(m.get("success", False))
            aqs = float(m.get("aqs", 0.0))

            if require_success and not success:
                continue
            if aqs_threshold is not None and aqs < aqs_threshold:
                continue

            # Build paths to the code files
            pytorch_fname = f"{kb_id}.py"        # kb_level_1_0000.py
            jax_fname = f"{kb_id}_jax.py"        # kb_level_1_0000_jax.py

            pytorch_path = os.path.join(run_dir, "pytorch_samples", pytorch_fname)
            jax_path = os.path.join(run_dir, "jax_outputs", jax_fname)

            # It’s fine if a path is missing, but warn so you know.
            if not os.path.exists(pytorch_path):
                print(f"[builder]   WARNING: missing PyTorch file: {pytorch_path}")
            if not os.path.exists(jax_path):
                print(f"[builder]   WARNING: missing JAX file: {jax_path}")

            row = {
                "kb_id": kb_id,
                "level": level,
                "prompt_tag": prompt_tag,
                "file": file_name,
                "aqs": aqs,
                "success": success,
                "runtime_norm": float(m.get("runtime_norm", 0.0)),
                "structure_score": float(m.get("structure_score", 0.0)),
                "ice_total": float(m.get("ice_total", 0.0)),
                "ice_usefulness": float(m.get("ice_usefulness", 0.0)),
                "ice_correctness": float(m.get("ice_correctness", 0.0)),
                "pytorch_path": pytorch_path,
                "jax_path": jax_path,
            }

            rows.append(row)

    print(f"[builder] Final dataset contains {len(rows)} rows.")

    os.makedirs(os.path.dirname(out_jsonl), exist_ok=True)
    with open(out_jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"[builder] Wrote → {out_jsonl}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs_root",
        type=str,
        required=True,
        help="Root directory containing per-run folders under results/runs",
    )
    ap.add_argument(
        "--out_jsonl",
        type=str,
        required=True,
        help="Output JSONL path for the paired dataset",
    )
    ap.add_argument(
        "--aqs_threshold",
        type=float,
        default=0.0,
        help="Minimum AQS required to keep an example (0–100 scale)",
    )
    ap.add_argument(
        "--require_success",
        action="store_true",
        help="If set, only keep rows where success==True",
    )
    args = ap.parse_args()

    build_dataset(
        runs_root=args.runs_root,
        out_jsonl=args.out_jsonl,
        aqs_threshold=args.aqs_threshold,
        require_success=args.require_success,
    )


if __name__ == "__main__":
    main()