# backend/src/prompt_run.py
import os, sys, json, argparse, csv, random
from pathlib import Path  # ← add this

# allow `from src.*` when executed as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.prompt_utils import load_and_render, lint_rendered, to_json  # noqa: E402
from src.code_extract import extract_python_block  # noqa: E402
from src.output_validator import validate_generated_code  # noqa: E402
from src.providers.factory import get_provider  # noqa: E402
from src.cache_utils import get_cached, set_cache  # ✅ new import for caching
# registry for quick reference
REGISTRY = {
    "base": "backend/prompts/pytorch_to_jax_base.yaml",
    "strict": "backend/prompts/pytorch_to_jax_strict.yaml",
}

# list of prompt templates to test
PROMPT_FILES = [
    "pytorch_to_jax_base.yaml",
    "pytorch_to_jax_strict.yaml",
    "pytorch_to_jax_erroraware.yaml",
    "pytorch_to_jax_reflect.yaml",
    "pytorch_to_jax_fewshot.yaml",
]
# directory paths
PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def evaluate_output(code_output: str) -> float:
    """
    Custom evaluation wrapper using validate_generated_code.
    Returns a numeric score (0–1) representing overall validity.
    """
    report = validate_generated_code(code_output)
    if not report:
        return 0.0
    score = sum([
        report.syntax_ok,
        report.has_forward,
        report.imports_ok,
        report.no_forbidden,
    ]) / 4.0
    return score


def run_prompt(provider, prompt_file: str, code_str: str, name: str, no_cache: bool = False):
    """
    Runs a single prompt template through the provider (LLM),
    with caching to avoid duplicate API calls.
    """
    template_path = PROMPT_DIR / prompt_file
    messages = load_and_render(template_path, {"code": code_str, "snippet_name": name})

    # lint check
    lint = lint_rendered(messages)
    if not lint["ok"]:
        print(f"[Lint Warning] {prompt_file} failed lint; counting as score=0.0")
    return "", 0.0, True   # return empty code but a valid row with score 0

    content = None
    cost_saved = 0

    # >>> cache bypass when --no-cache is used
    if not no_cache:
        cached_output = get_cached(prompt_file, code_str)
        if cached_output:
            print(f"[Cache] Using cached output for {prompt_file}")
            content = cached_output
            cost_saved = 1

    if content is None:
        try:
            content = provider.generate(messages)
            # only store if caching is enabled
            if not no_cache:
                set_cache(prompt_file, code_str, content)
        except Exception as e:
            print(f"[Provider Error] {e}")
            return None, 0.0, False

    # extract code from model output
    code = extract_python_block(content)
    score = evaluate_output(code)
    return code, score, cost_saved


def main():
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="strict", help="base|strict or YAML path")
    ap.add_argument("--snippet", default="examples/snippets/pt_linear_relu.py")
    ap.add_argument("--name", default="pt_linear_relu")
    ap.add_argument("--mode", default="mock", choices=["mock", "live"])
    ap.add_argument("--no-cache", action="store_true", help="Disable cached completions and force new API calls")  # ← add this
    args = ap.parse_args()

    provider = get_provider(args.mode)
    print(f"[INFO] Mode: {args.mode} — {'LIVE OpenRouter' if args.mode=='live' else 'MOCK'} | Cache: {'OFF' if args.no_cache else 'ON'}")


    # load the main snippet
    code_str = Path(args.snippet).read_text()

    # optional multi-snippet run
    snippet_paths = [
        "examples/snippets/pt_linear_relu.py",
        "examples/snippets/pt_conv_small.py",
        "examples/snippets/pt_mlp_small.py",
    ]

    # load whichever exist; fallback to default snippet repeated if missing
    subset = [Path(p).read_text() for p in snippet_paths if Path(p).exists()] or [code_str]    

    results_path = RESULTS_DIR / "prompt_eval.csv"
    with open(results_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "prompt", "score", "cost_saved"])

        for i, sample_code in enumerate(subset):
            best_prompt, best_score = None, -1
            best_output = None

            for prompt_file in PROMPT_FILES:
                print(f"\n=== Running {prompt_file} on sample {i} ===")
                code, score, cost_saved = run_prompt(
                    provider, prompt_file, sample_code, args.name, no_cache=args.no_cache  # ← pass it here
                )

                if code is None:
                    continue

                writer.writerow([i, prompt_file, score, cost_saved])
                print(f"[Result] {prompt_file}: score={score:.2f}")

                if score > best_score:
                    best_score, best_prompt, best_output = score, prompt_file, code

            print(f"\n>>> Best prompt for sample {i}: {best_prompt} (score={best_score:.2f})")

    print(f"\n✅ Evaluation complete. Results saved to {results_path}")


if __name__ == "__main__":
    main()
