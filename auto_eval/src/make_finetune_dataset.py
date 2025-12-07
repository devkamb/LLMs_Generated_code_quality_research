# src/make_finetune_dataset.py

import argparse
import json
import os
import random
from typing import Any, Dict, Iterable, List, Optional, Tuple


SYSTEM_PROMPT = (
    "You are an expert Python developer who translates PyTorch code into "
    "equivalent JAX/Flax.\n"
    "Maintain the original tensor logic and shapes while producing clean, "
    "runnable JAX code.\n"
    "Use `import jax`, `import jax.numpy as jnp`, and "
    "`from flax import linen as nn` when neural network layers are needed."
)


def read_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def passes_metric_filters(
    rec: Dict[str, Any],
    min_aqs: Optional[float],
    min_ice: Optional[float],
) -> bool:
    """
    Be robust to slightly different schemas:

    - AQS may live at rec["metrics"]["aqs"] or rec["aqs"]
    - ICE usefulness/correctness may live at
      rec["metrics"]["ice_usefulness"], rec["metrics"]["ice_correctness"]
    """

    metrics = rec.get("metrics", {})

    # AQS
    aqs = None
    if "aqs" in metrics:
        aqs = metrics["aqs"]
    elif "aqs" in rec:
        aqs = rec["aqs"]

    if min_aqs is not None and aqs is not None:
        if aqs < min_aqs:
            return False

    # ICE usefulness / correctness on 0–4 scale
    if min_ice is not None:
        ice_use = metrics.get("ice_usefulness")
        ice_corr = metrics.get("ice_correctness")

        # If we *have* ICE scores, enforce them; otherwise don't reject
        if ice_use is not None and ice_use < min_ice:
            return False
        if ice_corr is not None and ice_corr < min_ice:
            return False

    return True


def build_messages(
    pytorch_src: str,
    jax_src: str,
    include_level: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Build a single OpenAI fine-tune example:
    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."},
        {"role": "assistant", "content": "..."}
      ]
    }
    """

    extra_note = ""
    if include_level is not None:
        extra_note = f"\nThis example comes from a level_{include_level} kernel in KernelBench."

    user_content = (
        "Translate the following PyTorch code into runnable JAX/Flax.\n\n"
        "[PyTorch]\n"
        f"{pytorch_src}\n\n"
        "Output only valid Python code for the JAX/Flax version, "
        "with no explanations or markdown fences." + extra_note
    )

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": jax_src},
        ]
    }


def collect_examples(
    pairs_path: str,
    min_aqs: Optional[float],
    min_ice: Optional[float],
    max_examples: Optional[int],
) -> List[Dict[str, Any]]:
    examples: List[Dict[str, Any]] = []

    for rec in read_jsonl(pairs_path):
        if not passes_metric_filters(rec, min_aqs=min_aqs, min_ice=min_ice):
            continue

        pytorch_src = rec.get("pytorch") or rec.get("pytorch_code")
        jax_src = rec.get("jax") or rec.get("jax_code")

        if not pytorch_src or not jax_src:
            continue

        level = rec.get("level")
        ex = build_messages(pytorch_src, jax_src, include_level=level)
        examples.append(ex)

    # Deterministic shuffle
    random.Random(42).shuffle(examples)

    if max_examples is not None:
        examples = examples[:max_examples]

    return examples


def split_train_eval(
    examples: List[Dict[str, Any]],
    train_frac: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    n = len(examples)
    k = int(round(n * train_frac))
    train = examples[:k]
    eval_ = examples[k:]
    return train, eval_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pairs_file",
        default="data/kernelbench_pytorch_jax_pairs.jsonl",
        help="JSONL with PyTorch/JAX pairs and metrics.",
    )
    ap.add_argument(
        "--out_train",
        default="data/finetune_train.jsonl",
        help="Output JSONL for training set.",
    )
    ap.add_argument(
        "--out_eval",
        default="data/finetune_eval.jsonl",
        help="Output JSONL for eval set.",
    )
    ap.add_argument(
        "--train_frac",
        type=float,
        default=0.9,
        help="Fraction of examples to put in train split.",
    )
    ap.add_argument(
        "--min_aqs",
        type=float,
        default=60.0,
        help="Minimum AQS to keep an example (if AQS present).",
    )
    ap.add_argument(
        "--min_ice",
        type=float,
        default=2.0,
        help="Minimum ICE usefulness/correctness (0–4 scale) to keep (if present).",
    )
    ap.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of total examples (after filtering).",
    )
    args = ap.parse_args()

    examples = collect_examples(
        pairs_path=args.pairs_file,
        min_aqs=args.min_aqs,
        min_ice=args.min_ice,
        max_examples=args.max_examples,
    )

    print(f"Collected {len(examples)} examples after filtering.")

    train, eval_ = split_train_eval(examples, train_frac=args.train_frac)
    print(f" → Train: {len(train)}  Eval: {len(eval_)}")

    write_jsonl(args.out_train, train)
    write_jsonl(args.out_eval, eval_)

    print(f"Wrote train to: {args.out_train}")
    print(f"Wrote eval  to: {args.out_eval}")


if __name__ == "__main__":
    main()