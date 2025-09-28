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
    set_username,
    set_password,
    set_gcp_project_id,
    get_gcp_project_id,
    push_user_to_firestore,
)
from .model import translate_code
from termcolor import colored
from .model import select_model_id

def _read_code_from_stdin() -> str:
    print(colored("Paste source code. Finish with Ctrl-D (Linux/macOS) or Ctrl-Z+Enter (Windows).", "cyan"))
    return sys.stdin.read()

def _read_code_from_prompt() -> str:
    print(colored("Enter source code (end with a single line containing only 'END'):", "cyan"))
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
    # Interactive dialogue for init
    print(colored("Setup: framework-translator", "green"))
    username = args.username or input(colored("Choose a username: ", "cyan")).strip()
    if not username:
        print(colored("Username is required.", "red"), file=sys.stderr)
        return 1
    pwd = args.password or getpass(colored("Choose a password: ", "cyan"))
    confirm = getpass(colored("Confirm password: ", "cyan"))
    if not pwd or pwd != confirm:
        print(colored("Passwords do not match or empty.", "red"), file=sys.stderr)
        return 1
    key = args.api_key or getpass(colored("OpenAI API key: ", "cyan"))
    if not key:
        print(colored("No API key provided.", "red"), file=sys.stderr)
        return 1
    project_id = args.gcp_project_id or input(colored("GCP Project ID for Firestore (optional, Enter to skip): ", "cyan")).strip() or None
    if args.model:
        set_model_id(args.model)

    set_username(username)
    set_password(pwd)
    set_api_key(key)
    if project_id:
        set_gcp_project_id(project_id)

    cfg = load_config()
    print(colored("Configuration saved locally.", "green"))
    if "model" in cfg:
        print(colored(f"Default model: {cfg['model']}", "yellow"))

    uploaded = False
    if project_id:
        print(colored("Uploading user document to Firestore...", "cyan"))
        uploaded = push_user_to_firestore(cfg)
        if uploaded:
            print(colored("User document uploaded to Firestore.", "green"))
        else:
            print(colored("Failed to upload to Firestore. Check credentials and GOOGLE_APPLICATION_CREDENTIALS.", "red"), file=sys.stderr)
    else:
        print(colored("Skipped Firestore upload (no GCP Project ID).", "yellow"))
    return 0

def cmd_translate(args: argparse.Namespace) -> int:
    cfg = load_config()
    api_key = get_api_key(cfg)

    # Dialogue for missing inputs
    target_framework = args.target_framework or input(colored("Target framework (e.g., pytorch, tensorflow): ", "cyan")).strip()
    if not target_framework:
        print(colored("Target framework is required.", "red"), file=sys.stderr)
        return 1
    source_framework = args.source_framework
    if source_framework is None:
        src_in = input(colored("Source framework (Enter to let the model infer): ", "cyan")).strip()
        source_framework = src_in or None

    language = args.language or "python"
    if not args.language:
        lang_in = input(colored(f"Language [{language}]: ", "cyan")).strip().lower()
        if lang_in:
            language = lang_in

    group = args.group or "ml"
    if not args.group:
        grp_in = input(colored(f"Framework group [{group}]: ", "cyan")).strip().lower()
        if grp_in:
            group = grp_in

    reasoning = args.reasoning or "low"
    if not args.reasoning:
        rsn_in = input(colored(f"Reasoning level [minimal/low/medium/high] (default {reasoning}): ", "cyan")).strip().lower()
        if rsn_in in {"minimal", "low", "medium", "high"}:
            reasoning = rsn_in

    # Choose input method if not provided
    code: str
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                code = f.read()
        except Exception as e:
            print(colored(f"Failed to read file: {e}", "red"), file=sys.stderr)
            return 1
    elif args.stdin:
        code = _read_code_from_stdin()
    else:
        print(colored("Provide source code via one of the options:", "cyan"))
        print(colored("1) Paste (end with 'END' on its own line)", "cyan"))
        print(colored("2) File path", "cyan"))
        choice = input(colored("Select [1/2]: ", "cyan")).strip()
        if choice == "2":
            path = input(colored("Enter file path: ", "cyan")).strip()
            try:
                with open(path, "r", encoding="utf-8") as f:
                    code = f.read()
            except Exception as e:
                print(colored(f"Failed to read file: {e}", "red"), file=sys.stderr)
                return 1
        else:
            code = _read_code_from_prompt()

    # Determine model: CLI > config > auto-select
    model_id = args.model or get_model_id(cfg) or select_model_id(
        language=language,
        framework_group=group,
        target_framework=target_framework,
        reasoning_level=reasoning,
    )
    print(colored(f"Using model: {model_id}", "yellow"))

    try:
        output = translate_code(
            framework_code=code,
            target_framework=target_framework,
            model_id=model_id,
            reasoning_level=reasoning,
            language=language,
            framework_group=group,
            source_framework=source_framework,
            api_key=api_key,
        )
        print(output)
        return 0
    except Exception as e:
        print(colored(f"Translation failed: {e}", "red"), file=sys.stderr)
        return 2

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="framework-translator", description="Translate code across frameworks using an OpenAI fine-tuned model.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Configure OpenAI API key, username, and password.")
    p_init.add_argument("--api-key", help="OpenAI API key (if omitted, will prompt).")
    p_init.add_argument("--username", help="Username (if omitted, will prompt).")
    p_init.add_argument("--password", help="Password (if omitted, will prompt).")
    p_init.add_argument("--gcp-project-id", help="GCP Project ID for Firestore (if omitted, will prompt).")
    p_init.add_argument("--model", help="Default fine-tuned model id to use (optional).")
    p_init.set_defaults(func=cmd_init)

    p_tx = sub.add_parser("translate", help="Translate source code to a target framework.")
    p_tx.add_argument("--target-framework", help="Target framework name (free text).")
    p_tx.add_argument("--source-framework", help="Source framework name (optional; if omitted, model infers).")
    p_tx.add_argument("--language", choices=["python"], help="Programming language of the code.")
    p_tx.add_argument("--group", choices=["ml"], help="Framework group (domain/category).")
    p_tx.add_argument("--reasoning", choices=["minimal", "low", "medium", "high"], help="Reasoning level to hint to the model.")
    p_tx.add_argument("--model", help="Override model id for this run.")
    p_tx.add_argument("--file", help="Read source code from a file path.")
    p_tx.add_argument("--stdin", action="store_true", help="Read source code from stdin.")
    p_tx.set_defaults(func=cmd_translate)

    # Help subcommand unchanged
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