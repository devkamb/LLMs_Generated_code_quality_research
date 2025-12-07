import argparse
import json
import os
from pathlib import Path
from statistics import median

# --------------------------------------------------
# Helpers
# --------------------------------------------------

def load_json(path, default):
    if not path or not os.path.exists(path):
        return default
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return default


def clamp01(x):
    try:
        x = float(x)
    except Exception:
        return 0.0
    if x < 0:
        return 0
    if x > 1:
        return 1
    return x


def index_by_file(objs, file_key="file"):
    out = {}
    if isinstance(objs, dict):
        # support dict{"results":[...]}
        for key in ("results", "files", "data"):
            if key in objs and isinstance(objs[key], list):
                objs = objs[key]
                break
    if not isinstance(objs, list):
        return {}
    for d in objs:
        if isinstance(d, dict):
            fn = d.get(file_key)
            if fn:
                out[fn] = d
    return out


def infer_kb_id(file_name: str):
    if not file_name:
        return None
    base = file_name
    if base.endswith(".py"):
        base = base[:-3]
    if base.endswith("_jax"):
        base = base[:-4]
    return base or None


def infer_level_from_kb(kb_id: str):
    if not kb_id:
        return None
    parts = kb_id.split("_")
    # ["kb","level","1","0000"]
    if len(parts) >= 3 and parts[0] == "kb" and parts[1] == "level":
        return f"level_{parts[2]}"
    return None


def compute_runtime_baseline(run_rows):
    times = []
    for r in run_rows:
        if r.get("status") != "success":
            continue
        rt = r.get("runtime")
        if isinstance(rt, (int, float)) and rt > 0:
            times.append(rt)
    if not times:
        return 1.0
    return median(times)


# --------------------------------------------------
# AQS scoring
# --------------------------------------------------

def compute_aqs(runtime_norm: float,
                structure_score: float,
                ice_total: float,
                ice_max_total: float) -> float:
    """
    Return AQS on a 0–100 scale.

    If ICE has no signal (all zeros), fall back to runtime + structure only.
    """
    runtime_norm = clamp01(runtime_norm)
    structure_score = clamp01(structure_score)
    ice_total = float(ice_total or 0.0)

    if ice_max_total <= 0:
        # fallback mode
        w_ice, w_run, w_struct = 0.0, 0.7, 0.3
        ice_norm = 0.0
    else:
        w_ice, w_run, w_struct = 0.6, 0.25, 0.15
        ice_norm = clamp01(ice_total / 4.0)

    return float(100.0 * (
        w_ice * ice_norm +
        w_run * runtime_norm +
        w_struct * structure_score
    ))


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_results", required=True)
    parser.add_argument("--structure_json", required=True)
    parser.add_argument("--ice_json", required=False, default=None)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    # ------------------- Load Inputs -------------------
    run_raw = load_json(args.run_results, [])
    run_rows = run_raw.get("results", run_raw) if isinstance(run_raw, dict) else run_raw

    struct_by_file = index_by_file(load_json(args.structure_json, []))
    ice_raw = load_json(args.ice_json, []) if args.ice_json else []
    ice_by_file = index_by_file(ice_raw)

    # Determine if ICE has any non-zero signal
    ice_max_total = 0.0
    for d in ice_by_file.values():
        try:
            ice_max_total = max(ice_max_total, float(d.get("total", 0.0)))
        except:
            pass

    runtime_baseline = compute_runtime_baseline(run_rows)

    # ------------------- Per-file build -------------------
    per_file = []

    for r in run_rows:
        if not isinstance(r, dict):
            continue

        file_name = r.get("file") or r.get("filename")
        if not file_name:
            continue

        status = r.get("status", "unknown")
        success = (status == "success")

        # Runtime
        rt = r.get("runtime")
        if success and isinstance(rt, (int, float)) and rt > 0:
            runtime_norm = clamp01(runtime_baseline / rt)
        else:
            runtime_norm = 0.0

        # Structure
        srec = struct_by_file.get(file_name, {})
        structure_score = clamp01(
            srec.get("structure_score", srec.get("score", 0.0))
        )

        # ICE
        irec = ice_by_file.get(file_name, {})
        ice_total = float(irec.get("total", irec.get("ice_total", 0.0)) or 0.0)
        ice_use = float(irec.get("usefulness", irec.get("ice_usefulness", 0.0)) or 0.0)
        ice_corr = float(irec.get("correctness", irec.get("ice_correctness", 0.0)) or 0.0)

        # AQS
        if success:
            aqs = compute_aqs(
                runtime_norm=runtime_norm,
                structure_score=structure_score,
                ice_total=ice_total,
                ice_max_total=ice_max_total,
            )
        else:
            aqs = 0.0

        kb_id = infer_kb_id(file_name)
        level = infer_level_from_kb(kb_id)
        prompt_tag = r.get("prompt_tag", "")

        per_file.append({
            "file": file_name,
            "kb_id": kb_id,
            "level": level,
            "prompt_tag": prompt_tag,
            "status": status,
            "success": success,
            "runtime": rt,
            "runtime_norm": runtime_norm,
            "structure_score": structure_score,
            "ice_total": ice_total,
            "ice_usefulness": ice_use,
            "ice_correctness": ice_corr,
            "aqs": aqs,
        })

    # ------------------- Summary -------------------
    n = len(per_file)
    n_success = sum(1 for r in per_file if r["success"])
    avg_aqs = sum(r["aqs"] for r in per_file) / n if n else 0.0
    avg_ice = sum(r["ice_total"] for r in per_file) / n if n else 0.0
    avg_struct = sum(r["structure_score"] for r in per_file) / n if n else 0.0

    summary = {
        "num_files": n,
        "num_success": n_success,
        "success_rate": n_success / n if n else 0.0,
        "avg_aqs": avg_aqs,
        "avg_ice_total": avg_ice,
        "avg_structure_score": avg_struct,
        "runtime_baseline": runtime_baseline,
    }

    with open(os.path.join(args.outdir, "metrics_per_file.json"), "w") as f:
        json.dump(per_file, f, indent=2)

    with open(os.path.join(args.outdir, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[metrics] wrote per-file metrics → {args.outdir}/metrics_per_file.json")
    print(f"[metrics] wrote summary        → {args.outdir}/metrics_summary.json")


if __name__ == "__main__":
    main()