"""
Recompute AQS-like metrics for the reference KernelBench inline dataset.

Inputs (read-only):
  auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl

Outputs:
  prompt_experiments/results/kernelbench_inline_scored.jsonl

Metrics:
  - runtime: via auto_eval.src.runcode.run_code on the JAX code
  - structure_score: via auto_eval.src.structure_analyzer.score_file on the JAX code
  - ICE (usefulness/correctness): via auto_eval.src.llm_ice_evaluator.score_pair
  - AQS: via auto_eval.src.evaluate_metrics.compute_aqs

Environment:
  Requires OPENAI_API_KEY and optionally EVAL_MODEL (defaults to gpt-4o-mini)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict

from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from auto_eval.src.runcode import run_code
from auto_eval.src.structure_analyzer import score_file as structure_score_file
from auto_eval.src.llm_ice_evaluator import score_pair
from auto_eval.src.evaluate_metrics import compute_aqs


RAW_PATH = Path("auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl")
OUT_PATH = Path("prompt_experiments/results/kernelbench_inline_scored.jsonl")
TMP_PATH = Path("prompt_experiments/.tmp_ref_eval.py")


def strip_fences(code: str) -> str:
    t = code.strip()
    if not t.startswith("```"):
        return t
    lines = []
    for ln in code.splitlines():
        if ln.strip().startswith("```"):
            continue
        lines.append(ln)
    return "\n".join(lines)


def process_record(record: Dict, client: OpenAI, eval_model: str) -> Dict:
    pyt = record.get("pytorch_code", "")
    jax = strip_fences(record.get("jax_code", ""))

    # Runtime
    TMP_PATH.parent.mkdir(parents=True, exist_ok=True)
    TMP_PATH.write_text(jax, encoding="utf-8")
    run_res = run_code(str(TMP_PATH))
    runtime = float(run_res.get("runtime", 0.0)) if isinstance(run_res, dict) else 0.0
    status = run_res.get("status") if isinstance(run_res, dict) else "unknown"
    if status != "success":
        runtime = max(runtime, 0.0)

    # Structure
    struct_score = structure_score_file(TMP_PATH)
    try:
        struct_score = float(struct_score.get("score", 0.0))
    except Exception:
        struct_score = 0.0

    # Runtime normalization
    runtime_norm = 1.0 / (1.0 + max(0.0, runtime))
    runtime_norm = max(0.0, min(1.0, runtime_norm))

    # ICE
    ice_res = score_pair(original=pyt, translated=jax, client=client, model=eval_model, temperature=0.0)
    ice_total = float(ice_res.get("ice", 0.0))

    aqs = compute_aqs(runtime_norm, struct_score, ice_total=ice_total, ice_max_total=4.0)

    record.update(
        {
            "runtime": runtime,
            "runtime_status": status,
            "structure_score": struct_score,
            "ice_usefulness": ice_res.get("usefulness", 0.0),
            "ice_correctness": ice_res.get("correctness", 0.0),
            "ice_total": ice_total,
            "aqs_new": aqs,
        }
    )
    return record


def main() -> None:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not set")
    eval_model = os.getenv("EVAL_MODEL") or os.getenv("TRANSLATE_MODEL") or "gpt-4o-mini"
    client = OpenAI(api_key=api_key)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_f = OUT_PATH.open("w", encoding="utf-8")
    count = 0

    with RAW_PATH.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            scored = process_record(rec, client, eval_model)
            out_f.write(json.dumps(scored) + "\n")
            count += 1

    out_f.close()
    print(f"✓ wrote {count} scored records to {OUT_PATH}")


if __name__ == "__main__":
    main()
