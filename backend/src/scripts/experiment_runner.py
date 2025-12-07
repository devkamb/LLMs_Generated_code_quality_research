"""
Lightweight prompt experiment runner.

Usage:
    python -m backend.src.scripts.experiment_runner \
        --prompt prompts/structured.md \
        --tasks data/processed/metadata.jsonl \
        --model my-model-id \
        --output experiments/2024-xx-xx_run1/results.jsonl

This intentionally avoids vendor-specific SDKs; plug in your model call in
`generate_code`. The runner logs inputs/outputs/scores to keep experiments
reproducible and keeps raw data untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Optional

from auto_eval.src.structure_analyzer import score_file as structure_score_file  # type: ignore
from auto_eval.src.runcode import run_code  # type: ignore
from auto_eval.src.evaluate_metrics import compute_aqs  # type: ignore
from auto_eval.src.llm_ice_evaluator import score_pair  # type: ignore

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None


@dataclass
class Task:
    task_id: str
    task_description: str
    language: str
    test_expectations: Optional[str] = None
    reference_pytorch: Optional[str] = None
    reference_jax: Optional[str] = None


@dataclass
class Result:
    task_id: str
    prompt_path: str
    model_id: str
    seed: int
    elapsed_ms: float
    code: str
    score: Optional[float] = None
    error: Optional[str] = None


def read_prompt(prompt_path: Path) -> str:
    return prompt_path.read_text(encoding="utf-8")


def read_tasks(tasks_path: Path, limit: Optional[int]) -> List[Task]:
    tasks: List[Task] = []
    with tasks_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            tasks.append(
                Task(
                    task_id=record["id"],
                    task_description=record["task_description"],
                    language=record["language"],
                    test_expectations=record.get("test_expectations"),
                    reference_pytorch=record.get("reference_pytorch"),
                    reference_jax=record.get("reference_jax"),
                )
            )
            if limit is not None and len(tasks) >= limit:
                break
    return tasks


def render_prompt(template: str, task: Task) -> str:
    # Very small templating; swap braces if missing to avoid KeyErrors.
    return (
        template.replace("{{task_description}}", task.task_description)
        .replace("{{language}}", task.language)
        .replace("{{test_expectations}}", task.test_expectations or "")
        .replace("{{reference_pytorch}}", task.reference_pytorch or "")
        .replace("{{reference_jax}}", task.reference_jax or "")
    )


def generate_code(prompt: str, model_id: str, seed: int) -> str:
    """
    Calls the OpenAI API to generate code. Requires OPENAI_API_KEY in env.
    Uses deterministic seed if the model supports it.
    """
    if OpenAI is None:
        raise RuntimeError("openai package not installed; cannot generate code.")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment.")

    client = OpenAI(api_key=api_key)
    temperature = float(os.getenv("GENERATION_TEMP", "0.0"))
    response = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=temperature,
        top_p=0.9,
    )
    return response.choices[0].message.content or ""


def score_output(task: Task, code: str) -> Optional[float]:
    """
    Compute an AQS-like score using:
    - structure_analyzer.score_file (structure_score in 0..1)
    - runtime via runcode.run_code (runtime normalized)
    - ICE via llm_ice_evaluator.score_pair (0..4)
    """
    # Strip markdown fences if present.
    if code.strip().startswith("```"):
        cleaned_lines = []
        for line in code.splitlines():
            if line.strip().startswith("```"):
                continue
            cleaned_lines.append(line)
        code = "\n".join(cleaned_lines)

    # Write to a temp file to reuse existing analyzers.
    tmp_path = Path("prompt_experiments/.tmp_eval.py")
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path.write_text(code, encoding="utf-8")

    # Runtime
    run_res = run_code(str(tmp_path))
    runtime = run_res.get("runtime", 0.0) if isinstance(run_res, dict) else 0.0
    status = run_res.get("status") if isinstance(run_res, dict) else "unknown"
    if status != "success":
        return 0.0

    # Structure score (0..1)
    struct_score = structure_score_file(tmp_path)
    try:
        struct_score = float(struct_score.get("score", 0.0))  # type: ignore
    except Exception:
        struct_score = 0.0

    # Runtime normalization: faster is better; clamp to 0..1
    runtime_norm = 1.0 / (1.0 + max(0.0, float(runtime)))
    runtime_norm = max(0.0, min(1.0, runtime_norm))

    # ICE score (0..4)
    ice_score = 0.0
    try:
        eval_model = os.getenv("EVAL_MODEL") or os.getenv("TRANSLATE_MODEL") or "gpt-4o-mini"
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set for ICE scoring")
        client = OpenAI(api_key=api_key)
        ice_res = score_pair(
            original=task.reference_pytorch or "",
            translated=code,
            client=client,
            model=eval_model,
            temperature=0.0,
        )
        ice_score = float(ice_res.get("ice", 0.0))
    except Exception:
        ice_score = 0.0

    # AQS with ICE
    aqs = compute_aqs(runtime_norm, struct_score, ice_total=ice_score, ice_max_total=4.0)
    return aqs / 100.0


def run_experiments(tasks: Iterable[Task], prompt_path: Path, model_id: str, seed: int) -> List[Result]:
    template = read_prompt(prompt_path)
    results: List[Result] = []
    for task in tasks:
        prompt = render_prompt(template, task)
        start = time.time()
        try:
            code = generate_code(prompt, model_id, seed)
            score = score_output(task, code)
            error = None
        except Exception as exc:  # pragma: no cover - basic guardrail
            code = ""
            score = None
            error = str(exc)
        elapsed_ms = (time.time() - start) * 1000.0
        results.append(
            Result(
                task_id=task.task_id,
                prompt_path=str(prompt_path),
                model_id=model_id,
                seed=seed,
                elapsed_ms=elapsed_ms,
                code=code,
                score=score,
                error=error,
            )
        )
    return results


def write_results(results: List[Result], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r)) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run prompt-based code quality experiments.")
    parser.add_argument("--prompt", required=True, type=Path, help="Path to prompt template.")
    parser.add_argument("--tasks", required=True, type=Path, help="Path to tasks metadata JSONL.")
    parser.add_argument("--model", required=True, help="Model identifier.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of tasks.")
    parser.add_argument("--output", required=True, type=Path, help="Where to write results JSONL.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = read_tasks(args.tasks, args.limit)
    results = run_experiments(tasks, args.prompt, args.model, args.seed)
    write_results(results, args.output)
    print(f"Wrote {len(results)} results to {args.output}")


if __name__ == "__main__":
    main()
