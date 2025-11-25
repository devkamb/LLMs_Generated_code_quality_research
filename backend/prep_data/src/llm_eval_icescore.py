#!/usr/bin/env python
"""
llm_eval_icescore.py

ICE-style LLM evaluation for PyTorch -> JAX translations.

Given:
  - a directory of PyTorch snippets (originals)
  - a directory of JAX snippets (translations)

We call an LLM to score, for each pair, on:
  * usefulness (0–4)
  * functional_correctness (0–4)

and write a JSON file with one record per file.
"""

import os
import json
import argparse
from pathlib import Path
from typing import Optional, Dict, Any

from openai import OpenAI


def _load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _base_name(path: Path) -> str:
    # kb_level_1_0000.py -> kb_level_1_0000
    # kb_level_1_0000_jax.py -> kb_level_1_0000
    stem = path.stem
    if stem.endswith("_jax"):
        stem = stem[:-4]
    return stem


def _build_pairs(pytorch_dir: Path, jax_dir: Path):
    pytorch_files = { _base_name(p): p for p in pytorch_dir.glob("*.py") }
    jax_files     = { _base_name(p): p for p in jax_dir.glob("*.py") }

    keys = sorted(set(pytorch_files.keys()) & set(jax_files.keys()))
    pairs = [(k, pytorch_files[k], jax_files[k]) for k in keys]
    return pairs


def _make_client() -> OpenAI:
    return OpenAI()


def _score_pair(
    client: OpenAI,
    model: str,
    problem: str,
    output: str,
    reference: Optional[str] = None,
) -> Dict[str, Any]:
    """
    ICE-style prompt: ask the LLM to rate usefulness + functional correctness 0–4.

    The exact rubric is inspired by ICE-Score (Zhuo et al. 2024):
      - 0: completely unusable / wrong
      - 1: mostly wrong, maybe a tiny bit helpful
      - 2: mixed quality, partial solution
      - 3: mostly correct and useful, minor issues
      - 4: fully correct and clearly useful
    """

    system_msg = (
        "You are an expert code evaluator. "
        "You judge generated code for usefulness and functional correctness.\n"
        "You must respond ONLY in JSON with integer scores from 0 to 4.\n"
        "Higher is better. 4 means excellent, 0 means useless or wrong."
    )

    user_parts = [
        "You will evaluate a JAX/Flax translation of some original PyTorch code.",
        "",
        "Rate two aspects on a 0–4 integer scale:",
        "1) usefulness: How helpful is the JAX code as a drop-in replacement?",
        "   - 0: useless / unrelated",
        "   - 1: mostly wrong, barely helpful",
        "   - 2: partially useful, requires major edits",
        "   - 3: mostly useful, minor edits needed",
        "   - 4: fully useful and appropriate.",
        "",
        "2) functional_correctness: Does it implement the same behavior as the original?",
        "   - 0: completely incorrect or fails to match intention",
        "   - 1: mostly incorrect, major logic errors",
        "   - 2: partially correct, key cases missing or wrong",
        "   - 3: mostly correct, small mistakes only",
        "   - 4: fully correct (up to small cosmetic differences).",
        "",
        "Return ONLY a JSON object of the form:",
        '{"usefulness": INT, "functional_correctness": INT, "explanation": "short explanation"}',
        "No backticks, no markdown, no extra text.",
        "",
        "----- Original PyTorch code -----",
        problem,
        "",
        "----- JAX / Flax translation -----",
        output,
    ]

    if reference is not None:
        user_parts.extend([
            "",
            "----- Reference code (optional, you may use it for comparison) -----",
            reference,
        ])

    user_msg = "\n".join(user_parts)

    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    )

    raw = resp.choices[0].message.content or ""
    # Be defensive: try to find JSON in the response.
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # crude fallback: try to extract substring between first { and last }
        if "{" in raw and "}" in raw:
            sub = raw[raw.index("{") : raw.rindex("}") + 1]
            data = json.loads(sub)
        else:
            raise

    u = int(data.get("usefulness", 0))
    f = int(data.get("functional_correctness", 0))
    expl = str(data.get("explanation", "")).strip()

    # clamp to [0,4]
    u = max(0, min(4, u))
    f = max(0, min(4, f))

    return {
        "usefulness": u,
        "functional_correctness": f,
        "ice_avg": (u + f) / 2.0,
        "explanation": expl,
    }


def main():
    ap = argparse.ArgumentParser(description="ICE-style LLM evaluation for translations")
    ap.add_argument("--pytorch_dir", type=str, default="../data/pytorch_samples")
    ap.add_argument("--jax_dir", type=str, default="../data/jax_outputs")
    ap.add_argument("--out", type=str, required=True, help="Output JSON file")
    ap.add_argument(
        "--model_env",
        type=str,
        default="ICESCORE_MODEL",
        help="Env var for OpenAI model name (default: ICESCORE_MODEL or gpt-4.1-mini)",
    )
    args = ap.parse_args()

    root = Path(".").resolve()
    pytorch_dir = (root / args.pytorch_dir).resolve()
    jax_dir = (root / args.jax_dir).resolve()
    out_path = (root / args.out).resolve()

    if not pytorch_dir.exists():
        raise FileNotFoundError(f"Missing pytorch_dir: {pytorch_dir}")
    if not jax_dir.exists():
        raise FileNotFoundError(f"Missing jax_dir: {jax_dir}")

    pairs = _build_pairs(pytorch_dir, jax_dir)
    if not pairs:
        print(f"No matching pairs between {pytorch_dir} and {jax_dir}")
        return

    model = os.getenv(args.model_env, "gpt-4.1-mini")
    client = _make_client()

    results = []
    print(f"Evaluating {len(pairs)} pairs with model={model} ...")

    for key, p_path, j_path in pairs:
        problem = _load_text(p_path)
        output = _load_text(j_path)

        try:
            scores = _score_pair(client, model, problem=problem, output=output)
            rec = {"file": j_path.name}
            rec.update(scores)
            results.append(rec)
            print(f"• {j_path.name}: u={scores['usefulness']} f={scores['functional_correctness']}")
        except Exception as e:
            # On failure, record zeros so we don't break aggregation
            print(f"!! LLM eval failed on {j_path.name}: {e}")
            results.append({
                "file": j_path.name,
                "usefulness": 0,
                "functional_correctness": 0,
                "ice_avg": 0.0,
                "explanation": f"LLM eval error: {e}",
            })

    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n✅ wrote ICE-style scores for {len(results)} files → {out_path}")


if __name__ == "__main__":
    main()