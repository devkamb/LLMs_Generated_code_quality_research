# research/tools/prompt_lint.py
import argparse, json, os, sys
from pathlib import Path

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.prompt_utils import load_and_render, lint_rendered  # noqa: E402

def parse_vars(kvs):
    out = {}
    for kv in kvs:
        if "=" not in kv:
            raise SystemExit("Use --var key=value or --var key=@path")
        k, v = kv.split("=", 1)
        if v.startswith("@"):
            v = Path(v[1:]).read_text()
        out[k] = v
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("yaml_file")
    ap.add_argument("--var", action="append", default=[], help="key=value or key=@path")
    args = ap.parse_args()

    vars_map = parse_vars(args.var)
    messages = load_and_render(args.yaml_file, vars_map)
    result = lint_rendered(messages)
    print(json.dumps(result, indent=2))
