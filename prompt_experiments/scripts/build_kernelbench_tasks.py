"""
Builds a derived tasks JSONL from the raw kernelbench file (read-only).

Input (read-only): auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl
Output: prompt_experiments/results/kernelbench_tasks.jsonl

Each task contains:
- id
- task_description (asks to produce clear, correct PyTorch code semantically aligned with JAX reference)
- language
- reference_pytorch (for comparison)
- reference_jax (for semantics anchor)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


RAW_PATH = Path("auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl")
OUT_PATH = Path("prompt_experiments/results/kernelbench_tasks.jsonl")


def to_task(record: Dict) -> Dict:
    return {
        "id": record["kb_id"],
        "level": record.get("level"),
        "prompt_tag": record.get("prompt_tag"),
        "task_description": (
            "Given a PyTorch kernel, refactor or rewrite it for clarity and correctness while "
            "preserving semantics. Use the JAX reference as the ground-truth behavior. "
            "Avoid unnecessary complexity; keep inputs/outputs consistent."
        ),
        "language": "python",
        "reference_pytorch": record.get("pytorch_code"),
        "reference_jax": record.get("jax_code"),
    }


def build_tasks() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open() as fin, OUT_PATH.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            task = to_task(record)
            fout.write(json.dumps(task) + "\n")
    print(f"Wrote derived tasks to {OUT_PATH}")


if __name__ == "__main__":
    build_tasks()
