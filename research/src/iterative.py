# research/src/iterative.py
from __future__ import annotations
from typing import Dict, Any, Tuple, List
import os, json
from pathlib import Path

from src.prompt_utils import load_and_render, lint_rendered
from src.providers.factory import get_provider
from src.code_extract import extract_python_block
from src.output_validator import validate_generated_code

# --- helpers -----------------------------------------------------------------

def _summarize_fail(report) -> List[str]:
    """Turn the validator report into short fix instructions."""
    fixes = []
    if not report.syntax_ok:
        fixes.append("Fix Python syntax so code parses with ast.parse.")
    if not report.has_forward:
        fixes.append("Define exactly one entry def forward(x, params): with correct signature.")
    if not report.imports_ok:
        fixes.append("Use only 'import jax' and 'import jax.numpy as jnp'; remove torch/tensorflow/others.")
    if not report.no_forbidden:
        fixes.append("Remove forbidden constructs (printing, networking, file I/O, randomness, global state).")
    return fixes

def _make_refine_message(original_code: str, previous_output: str, validator_fixes: List[str]) -> str:
    """User message appended for a refinement round."""
    checklist = "\n".join(f"- {x}" for x in validator_fixes) or "- (no issues detected)"
    return (
        "REFINE THE PREVIOUS OUTPUT.\n\n"
        "## ORIGINAL PYTORCH SNIPPET (for reference)\n"
        "```python\n" + original_code.strip() + "\n```\n\n"
        "## YOUR LAST OUTPUT (JAX)\n"
        "```python\n" + previous_output.strip() + "\n```\n\n"
        "## FIXES REQUIRED\n" + checklist + "\n\n"
        "Return only one fenced Python block. Keep the same contract and checklist."
    )

# --- public API ---------------------------------------------------------------

def translate_once(messages: List[Dict[str,str]], mode: str) -> Tuple[str, Dict[str,Any]]:
    """Single call to a provider; returns (generated_code, meta)."""
    provider = get_provider(mode)
    content = provider.generate(messages)
    code = extract_python_block(content)
    report = validate_generated_code(code)
    return code, {"content": content, "report": report}

def run_iterative(
    code_str: str,
    snippet_name: str,
    template_path: str,
    mode: str = "mock",
    max_iters: int = 3,
    allow_live_fallback: bool = True,
    out_dir: str = "logs/iter_runs",
) -> Dict[str, Any]:
    """
    Run iterative prompting until validation passes or retries exhausted.
    Returns dict with final code, passes, attempts metadata.
    """
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # round 0: render + lint
    messages = load_and_render(template_path, {"code": code_str, "snippet_name": snippet_name})
    lint = lint_rendered(messages)
    if not lint["ok"]:
        return {"ok": False, "reason": "lint_failed", "lint": lint, "attempts": []}

    attempts = []
    current_messages = messages[:]  # copy

    for step in range(1, max_iters + 1):
        try:
            code, meta = translate_once(current_messages, mode=mode)
        except Exception as e:
            msg = str(e)
            if (mode == "live" and allow_live_fallback and ("402" in msg or "Insufficient credits" in msg)):
                # fall back to mock once
                mode = "mock"
                code, meta = translate_once(current_messages, mode=mode)
            else:
                return {"ok": False, "reason": "provider_error", "error": msg, "attempts": attempts}

        report = meta["report"]
        passes = report.syntax_ok and report.has_forward and report.imports_ok and report.no_forbidden

        # log attempt
        attempt_path = Path(out_dir) / f"{snippet_name}_step{step}.py"
        attempt_path.write_text(code)
        attempts.append({
            "step": step,
            "mode": mode,
            "passes": passes,
            "report": {
                "syntax_ok": report.syntax_ok,
                "has_forward": report.has_forward,
                "imports_ok": report.imports_ok,
                "no_forbidden": report.no_forbidden,
            },
            "saved_to": str(attempt_path),
        })

        if passes:
            return {
                "ok": True,
                "final_code": code,
                "lint": lint,
                "attempts": attempts,
                "steps_used": step,
            }

        # build a refinement round: append a corrective user message
        fixes = _summarize_fail(report)
        refine_msg = _make_refine_message(code_str, code, fixes)
        current_messages = current_messages + [{"role": "user", "content": refine_msg}]

    return {
        "ok": False,
        "reason": "max_iters_reached",
        "lint": lint,
        "attempts": attempts,
    }
