<<<<<<< research/src/prompt_run.py
# research/src/prompt_run.py
import os, sys, json, argparse
from pathlib import Path

# allow `from src.*` when executed as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.prompt_utils import load_and_render, lint_rendered, to_json  # noqa: E402
from src.code_extract import extract_python_block  # noqa: E402
from src.output_validator import validate_generated_code  # noqa: E402
from src.providers.factory import get_provider  # noqa: E402

REGISTRY = {
    "base": "research/prompts/pytorch_to_jax_base.yaml",
    "strict": "research/prompts/pytorch_to_jax_strict.yaml",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="strict", help="base|strict or YAML path")
    ap.add_argument("--snippet", default="examples/snippets/pt_linear_relu.py")
    ap.add_argument("--name", default="pt_linear_relu")
    ap.add_argument("--mode", default="mock", choices=["mock", "live"])
<<<<<<< research/src/prompt_run.py
=======
    # NEW:
    ap.add_argument("--iter", action="store_true", help="Enable iterative prompting loop")
    ap.add_argument("--max-iters", type=int, default=3, help="Max refinement rounds when --iter")
>>>>>>> research/src/prompt_run.py
    args = ap.parse_args()

    template_path = REGISTRY.get(args.template, args.template)
    code_str = Path(args.snippet).read_text()

<<<<<<< research/src/prompt_run.py
    # 1) render messages
    messages = load_and_render(template_path, {"code": code_str, "snippet_name": args.name})
    print("== MESSAGES ==")
    print(to_json(messages))

    # 2) lint
    lint = lint_rendered(messages)
    print("\n== LINT ==")
    print(json.dumps(lint, indent=2))
    if not lint["ok"]:
        print("\nLint failed; stop.")
        sys.exit(1)

    # 3) generate (mock by default; live may error if credits/config missing)
    provider = get_provider(args.mode)
    try:
        content = provider.generate(messages)
    except Exception as e:
        msg = str(e)
        # auto-fallback only when running live and credits are missing
        if args.mode == "live" and ("402" in msg or "Insufficient credits" in msg):
            print("\n[Notice] OpenRouter credits missing/insufficient; falling back to mock.\n")
            provider = get_provider("mock")
            content = provider.generate(messages)
        else:
            print(f"\n[Provider Error] {e}")
            sys.exit(2)

    print("\n== COMPLETION (truncated) ==")
    print(content[:300] + ("..." if len(content) > 300 else ""))

    # 4) extract code
    code = extract_python_block(content)

    # 5) validate
    report = validate_generated_code(code)
    print("\n== VALIDATION ==")
    print(report)

    ok = report.syntax_ok and report.has_forward and report.imports_ok and report.no_forbidden
    print("\n✅ OK" if ok else "\n❌ FAIL")
    sys.exit(0 if ok else 3)

if __name__ == "__main__":
    main()
=======
    if args.iter:
        result = run_iterative(
            code_str=code_str,
            snippet_name=args.name,
            template_path=template_path,
            mode=args.mode,
            max_iters=args.max_iters,
            allow_live_fallback=True,
            out_dir="logs/iter_runs",
        )
        print(json.dumps(result, indent=2, default=str))
        print("\n✅ OK" if result.get("ok") else "\n❌ FAIL")
        sys.exit(0 if result.get("ok") else 3)
>>>>>>> research/src/prompt_run.py
