# src/llm_ice_evaluator.py

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

from openai import OpenAI
from tqdm import tqdm


ICE_SYSTEM_PROMPT = """
You are an expert code evaluator.

You will be given:
  (a) an ORIGINAL PyTorch snippet, and
  (b) a TRANSLATED JAX/Flax snippet.

Your job is to rate the translation on a 0–4 scale for:
  1. USEFULNESS: How useful is the translated code as a drop-in replacement?
  2. FUNCTIONAL CORRECTNESS: How likely is it that the translated code preserves
     the same functionality as the original?

Use the following rubric (inspired by ICE-Score):

USEFULNESS
  0 = Useless: cannot run, missing key parts, or totally irrelevant.
  1 = Barely useful: some resemblance, but major pieces missing or broken.
  2 = Partially useful: some parts are good, but there are significant issues.
  3 = Mostly useful: can be adapted with minor fixes; good structural match.
  4 = Highly useful: close to drop-in; sane imports, shapes, and structure.

FUNCTIONAL CORRECTNESS
  0 = Certainly incorrect: logic badly wrong or missing.
  1 = Very likely incorrect: serious mismatches (wrong layers, wrong shapes).
  2 = Unclear / mixed: some parts correct, others questionable.
  3 = Probably correct: mostly faithful with minor differences.
  4 = Very likely correct: strong evidence of semantic equivalence.

IMPORTANT:
  - Pay close attention to tensor shapes and data flow.
  - If the translated code shrinks tensors drastically compared to the original
    without explanation, penalize USEFULNESS and possibly CORRECTNESS.
  - If the translation uses unsupported APIs or clearly invalid code, penalize.

Respond in pure JSON with keys:
  usefulness: float (0–4)
  correctness: float (0–4)
  ice: float (average of usefulness and correctness)
  explanation: short natural-language explanation
"""


def _build_user_prompt(original: str, translated: str) -> str:
    return f"""
[ORIGINAL PYTORCH CODE]
{original}

[TRANSLATED JAX/FLAX CODE]
{translated}

Compare the two snippets following the rubric. Return JSON only.
""".strip()


def score_pair(
    original: str,
    translated: str,
    *,
    client: OpenAI,
    model: str,
    temperature: float = 0.0,
) -> Dict[str, Any]:
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": ICE_SYSTEM_PROMPT},
            {"role": "user", "content": _build_user_prompt(original, translated)},
        ],
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(raw)
    except Exception:
        # Fallback: treat it as explanation only
        data = {
            "usefulness": 0.0,
            "correctness": 0.0,
            "ice": 0.0,
            "explanation": f"Parse error; raw response: {raw[:400]}",
        }

    # Normalize fields
    u = float(data.get("usefulness", 0.0))
    c = float(data.get("correctness", 0.0))
    ice = float(data.get("ice", (u + c) / 2.0)) if (u or c) else 0.0
    exp = str(data.get("explanation", ""))

    return {
        "usefulness": max(0.0, min(4.0, u)),
        "correctness": max(0.0, min(4.0, c)),
        "ice": max(0.0, min(4.0, ice)),
        "explanation": exp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="LLM-based ICE-style evaluator for PyTorch→JAX translations")
    ap.add_argument("--pytorch_dir", default="data/pytorch_samples", help="Directory with original PyTorch .py files")
    ap.add_argument("--jax_dir", default="data/jax_outputs", help="Directory with translated JAX .py files")
    ap.add_argument("--run_results", default="results/run_results.json", help="run_results.json to filter by status")
    ap.add_argument("--out", default="results/ice_scores.json", help="Output JSON file with ICE-style scores")
    ap.add_argument("--model_env", default="EVAL_MODEL", help="Env var containing model name")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_files", type=int, default=0, help="Optional cap on number of files to score (0 = all)")

    args = ap.parse_args()

    model = os.getenv(args.model_env, os.getenv("TRANSLATE_MODEL", "gpt-4.1-mini"))
    client = OpenAI()

    pyt_dir = Path(args.pytorch_dir)
    jax_dir = Path(args.jax_dir)
    run_results_path = Path(args.run_results)

    run_data = json.loads(run_results_path.read_text(encoding="utf-8"))
    # Only consider files that actually ran (success or error/timeout), and
    # for ICE we usually care about ones that at least don't crash on import.
    candidates = [d["file"] for d in run_data if d.get("status") == "success"]

    if args.max_files > 0:
        candidates = candidates[: args.max_files]

    scores: Dict[str, Dict[str, Any]] = {}

    for fname in tqdm(candidates, desc="ICE evaluating"):
        jax_path = jax_dir / fname
        if not jax_path.exists():
            continue

        # original name: strip _jax suffix
        stem = jax_path.stem  # e.g., kb_level_1_0000_jax
        if stem.endswith("_jax"):
            orig_stem = stem[:-4]
        else:
            orig_stem = stem
        pyt_path = pyt_dir / f"{orig_stem}.py"
        if not pyt_path.exists():
            continue

        original = pyt_path.read_text(encoding="utf-8")
        translated = jax_path.read_text(encoding="utf-8")

        scores[fname] = score_pair(
            original=original,
            translated=translated,
            client=client,
            model=model,
            temperature=args.temperature,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"✅ wrote ICE-style scores for {len(scores)} files → {out_path}")


if __name__ == "__main__":
    main()