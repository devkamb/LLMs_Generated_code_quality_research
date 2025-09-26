import argparse
import sys
from getpass import getpass
from typing import Optional
from .config import (
    load_config,
    save_config,
    set_api_key,
    get_api_key,
    set_model_id,
    get_model_id,
)
from .model import translate_code

def _read_code_from_stdin() -> str:
    print("Paste source code. Finish with Ctrl-D (Linux/macOS) or Ctrl-Z+Enter (Windows).")
    return sys.stdin.read()

def _read_code_from_prompt() -> str:
    print("Enter source code (end with a single line containing only 'END'):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines)

def cmd_init(args: argparse.Namespace) -> int:
    key = args.api_key or getpass("OpenAI API key: ")
    if not key:
        print("No key provided.", file=sys.stderr)
        return 1
    set_api_key(key)
    if args.model:
        set_model_id(args.model)
    cfg = load_config()
    print("Configuration saved.")
    if "model" in cfg:
        print(f"Default model set to: {cfg['model']}")
    return 0

def cmd_translate(args: argparse.Namespace) -> int:
    cfg = load_config()
    api_key = get_api_key(cfg)
    model_id = args.model or get_model_id(cfg)
    if not model_id:
        print("No model configured. Pass --model or run `framework-translator init --model <model_id>`.", file=sys.stderr)
        return 1

    code: str
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                code = f.read()
        except Exception as e:
            print(f"Failed to read file: {e}", file=sys.stderr)
            return 1
    else:
        code = _read_code_from_stdin() if args.stdin else _read_code_from_prompt()

    try:
        output = translate_code(
            framework_code=code,
            target_framework=args.target_framework,
            model_id=model_id,
            reasoning_level=args.reasoning,
            language=args.language,
            framework_group=args.group,
            source_framework=args.source_framework,
            api_key=api_key,
        )
        print(output)
        return 0
    except Exception as e:
        print(f"Translation failed: {e}", file=sys.stderr)
        return 2

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="framework-translator", description="Translate code across frameworks using an OpenAI fine-tuned model.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Configure OpenAI API key and default model.")
    p_init.add_argument("--api-key", help="OpenAI API key (if omitted, will prompt).")
    p_init.add_argument("--model", help="Default fine-tuned model id to use.")
    p_init.set_defaults(func=cmd_init)

    p_tx = sub.add_parser("translate", help="Translate source code to a target framework.")
    p_tx.add_argument("--target-framework", required=True, help="Target framework name (free text).")
    p_tx.add_argument("--source-framework", help="Source framework name (optional; if omitted, model infers).")
    p_tx.add_argument("--language", choices=["python"], default="python", help="Programming language of the code.")
    p_tx.add_argument("--group", choices=["ml"], default="ml", help="Framework group (domain/category).")
    p_tx.add_argument("--reasoning", choices=["minimal", "low", "medium", "high"], default="low", help="Reasoning level to hint to the model.")
    p_tx.add_argument("--model", help="Override model id for this run.")
    p_tx.add_argument("--file", help="Read source code from a file path.")
    p_tx.add_argument("--stdin", action="store_true", help="Read source code from stdin.")
    p_tx.set_defaults(func=cmd_translate)

    # New: general help subcommand and translate-specific help
    def _cmd_help(args: argparse.Namespace) -> int:
        if getattr(args, "topic", None) == "translate":
            p_tx.print_help()
        else:
            parser.print_help()
        return 0

    p_help = sub.add_parser("help", help="Show general help or help for a specific subcommand.")
    p_help.add_argument("topic", nargs="?", choices=["translate"], help="Subcommand to show help for (e.g., 'translate').")
    p_help.set_defaults(func=_cmd_help)

    args = parser.parse_args(argv)
    return args.func(args)

if __name__ == "__main__":
    raise SystemExit(main())
