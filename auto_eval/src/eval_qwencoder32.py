#!/usr/bin/env python3
"""
Evaluate a HF chat model (e.g., QwenCoder-2.5-32B or a fine-tuned variant)
on the inline KernelBench data, using the same scoring pipeline:
  - translate PyTorch -> JAX with a strict, runnable prompt
  - run JAX files
  - compute structure scores
  - aggregate metrics via the existing evaluate_metrics logic

Outputs go to a fresh run directory; the source dataset is not modified.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import evaluate_metrics as metrics
from runcode import run_code
from structure_analyzer import analyze_folder


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def build_prompt(pytorch_src: str) -> tuple[str, str]:
    system = (
        "You are an expert in PyTorch-to-JAX/Flax code translation. "
        "Produce runnable JAX/Flax code that preserves tensor logic and shapes. "
        "Do not emit markdown or fences. Return only the JAX/Flax module."
    )
    user = f"""
Convert the following PyTorch code into runnable JAX/Flax. Requirements:
- Imports: use `import jax`, `import jax.numpy as jnp`; use `from flax import linen as nn` only if needed.
- Remove all torch usage.
- Target CPU/general JAX (no .cuda()).
- Keep structure close to the original so alignment is easy.
- Output: ONLY the self-contained JAX/Flax Python module. No markdown, no fences, no commentary.

[PyTorch snippet]
{pytorch_src}
""".strip()
    return system, user


def load_hf_model(model_name: str, dtype: str = "bfloat16", device_map: str = "auto"):
    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return model, tokenizer


def translate_one(model, tokenizer, pytorch_src: str,
                  max_new_tokens: int = 1024,
                  temperature: float = 0.0,
                  top_p: float = 0.9) -> str:
    system, user = build_prompt(pytorch_src)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=temperature > 0,
        )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text.strip()


# ---------------------------------------------------------------------------
# Metrics (reuse evaluate_metrics logic)
# ---------------------------------------------------------------------------

def aggregate_metrics(run_json: Path, struct_json: Path, outdir: Path, ice_json: Optional[Path] = None):
    run_raw = metrics.load_json(str(run_json), [])
    run_rows = run_raw.get("results", run_raw) if isinstance(run_raw, dict) else run_raw

    struct_by_file = metrics.index_by_file(metrics.load_json(str(struct_json), []))
    ice_raw = metrics.load_json(str(ice_json), []) if ice_json else []
    ice_by_file = metrics.index_by_file(ice_raw)

    ice_max_total = 0.0
    for d in ice_by_file.values():
        try:
            ice_max_total = max(ice_max_total, float(d.get("total", 0.0)))
        except Exception:
            pass

    runtime_baseline = metrics.compute_runtime_baseline(run_rows)

    per_file = []
    for r in run_rows:
        if not isinstance(r, dict):
            continue
        file_name = r.get("file") or r.get("filename")
        if not file_name:
            continue

        status = r.get("status", "unknown")
        success = (status == "success")

        rt = r.get("runtime")
        if success and isinstance(rt, (int, float)) and rt > 0:
            runtime_norm = metrics.clamp01(runtime_baseline / rt)
        else:
            runtime_norm = 0.0

        srec = struct_by_file.get(file_name, {})
        structure_score = metrics.clamp01(srec.get("structure_score", srec.get("score", 0.0)))

        irec = ice_by_file.get(file_name, {})
        ice_total = float(irec.get("total", irec.get("ice_total", 0.0)) or 0.0)
        ice_use = float(irec.get("usefulness", irec.get("ice_usefulness", 0.0)) or 0.0)
        ice_corr = float(irec.get("correctness", irec.get("ice_correctness", 0.0)) or 0.0)

        if success:
            aqs = metrics.compute_aqs(
                runtime_norm=runtime_norm,
                structure_score=structure_score,
                ice_total=ice_total,
                ice_max_total=ice_max_total,
            )
        else:
            aqs = 0.0

        kb_id = metrics.infer_kb_id(file_name)
        level = metrics.infer_level_from_kb(kb_id)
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

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "metrics_per_file.json").write_text(json.dumps(per_file, indent=2), encoding="utf-8")
    (outdir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[metrics] wrote per-file metrics → {outdir}/metrics_per_file.json")
    print(f"[metrics] wrote summary         → {outdir}/metrics_summary.json")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Evaluate QwenCoder (or other HF chat model) on KernelBench inline data.")
    ap.add_argument("--input-jsonl", type=str,
                    default="auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl",
                    help="Inline KernelBench JSONL with fields: pytorch_code, jax_code, kb_id, level, etc.")
    ap.add_argument("--out-dir", type=str, default=None,
                    help="Output directory. Default: auto_eval/results/runs/qwencoder_eval_<timestamp>")
    ap.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-Coder-32B-Instruct",
                    help="HF model id or local path (use client's fine-tuned path if provided).")
    ap.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16"])
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on number of examples.")
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    out_dir = Path(args.out_dir or f"auto_eval/results/runs/qwencoder_eval_{ts}")
    pytorch_dir = out_dir / "pytorch_samples_qwen32"
    jax_dir = out_dir / "jax_outputs_qwen32"
    run_json = out_dir / "run_results.json"
    struct_json = out_dir / "structure_scores.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    pytorch_dir.mkdir(parents=True, exist_ok=True)
    jax_dir.mkdir(parents=True, exist_ok=True)

    print(f"[config] model={args.model_name} dtype={args.dtype} device_map={args.device_map}")
    model, tokenizer = load_hf_model(args.model_name, dtype=args.dtype, device_map=args.device_map)

    rows = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for ln in f:
            rows.append(json.loads(ln))
    if args.limit:
        rows = rows[: args.limit]
    print(f"[data] loaded {len(rows)} examples from {args.input_jsonl}")

    written = []
    for idx, row in enumerate(rows):
        kb_id = row.get("kb_id") or f"kb_custom_{idx:04d}"
        fname = f"{kb_id}.py"
        pytorch_path = pytorch_dir / fname
        pytorch_src = row.get("pytorch_code", "")
        pytorch_path.write_text(pytorch_src, encoding="utf-8")

        jax_code = translate_one(
            model=model,
            tokenizer=tokenizer,
            pytorch_src=pytorch_src,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        jax_path = jax_dir / fname.replace(".py", "_jax.py")
        jax_path.write_text(jax_code, encoding="utf-8")
        written.append((fname, jax_path.name))

    print(f"[translate] wrote {len(written)} JAX files → {jax_dir}")

    run_rows = []
    for path in sorted(jax_dir.glob("*.py")):
        res = run_code(str(path))
        res["file"] = path.name
        run_rows.append(res)
    run_json.write_text(json.dumps(run_rows, indent=2), encoding="utf-8")
    print(f"[run] wrote run_results → {run_json}")

    analyze_folder(jax_dir, struct_json)
    aggregate_metrics(run_json, struct_json, out_dir, ice_json=None)
    print(f"[done] Run dir: {out_dir}")


if __name__ == "__main__":
    main()
