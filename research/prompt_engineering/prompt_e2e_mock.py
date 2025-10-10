# research/src/prompt_e2e_mock.py
import os, sys, json
from pathlib import Path

# Allow `from src.*` imports when running as a script
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.prompt_utils import load_and_render, lint_rendered, to_json  # noqa: E402
# Try to use a registry module if it exists; otherwise fall back to a local resolver.
try:
    from src.prompt_registry import resolve  # noqa: E402
except Exception:
    def resolve(name_or_path: str) -> str:
        # Lightweight resolver: map short names to YAML paths
        return {
            "base": "research/prompts/pytorch_to_jax_base.yaml",
            "strict": "research/prompts/pytorch_to_jax_strict.yaml",
        }.get(name_or_path, name_or_path)

from src.mock_llm import MockLLM  # noqa: E402
from src.code_extract import extract_python_block  # noqa: E402
from src.output_validator import validate_generated_code  # noqa: E402


def main(template="strict", snippet="examples/snippets/pt_linear_relu.py", name="pt_linear_relu"):
    template_path = resolve(template)
    code_str = Path(snippet).read_text()

    # 1) Render messages from YAML
    messages = load_and_render(template_path, {"code": code_str, "snippet_name": name})
    print("== RENDERED MESSAGES ==")
    print(to_json(messages))

    # 2) Lint instructions (no API cost)
    lint = lint_rendered(messages)
    print("\n== LINT REPORT ==")
    print(json.dumps(lint, indent=2))
    if not lint["ok"]:
        print("\nLint failed; stop here.")
        sys.exit(1)

    # 3) 'Generate' with mock LLM (no API)
    mock = MockLLM()
    content = mock.generate(messages)
    print("\n== MOCK COMPLETION (truncated) ==")
    print(content[:300] + ("..." if len(content) > 300 else ""))

    # 4) Extract code block
    code = extract_python_block(content)

    # 5) Validate generated code (static checks)
    report = validate_generated_code(code)
    print("\n== VALIDATION REPORT ==")
    print(report)

    # 6) Final verdict
    if report.syntax_ok and report.has_forward and report.imports_ok and report.no_forbidden:
        print("\n✅ VALIDATION: OK")
        sys.exit(0)
    else:
        print("\n❌ VALIDATION: FAILED")
        sys.exit(2)


if __name__ == "__main__":
    # Optional args: template, snippet, name
    t = sys.argv[1] if len(sys.argv) > 1 else "strict"
    s = sys.argv[2] if len(sys.argv) > 2 else "examples/snippets/pt_linear_relu.py"
    n = sys.argv[3] if len(sys.argv) > 3 else "pt_linear_relu"
    main(t, s, n)
