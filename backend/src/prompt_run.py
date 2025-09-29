# ... existing imports ...
from src.iterative import run_iterative  # NEW

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", default="strict", help="base|strict or YAML path")
    ap.add_argument("--snippet", default="examples/snippets/pt_linear_relu.py")
    ap.add_argument("--name", default="pt_linear_relu")
    ap.add_argument("--mode", default="mock", choices=["mock", "live"])
    # NEW:
    ap.add_argument("--iter", action="store_true", help="Enable iterative prompting loop")
    ap.add_argument("--max-iters", type=int, default=3, help="Max refinement rounds when --iter")
    args = ap.parse_args()

    template_path = REGISTRY.get(args.template, args.template)
    code_str = Path(args.snippet).read_text()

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
