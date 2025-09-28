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
from .model import select_model_id

Fore = None
Style = None

def _read_code_from_stdin() -> str:
    print(f"{Fore.CYAN}Paste source code. Finish with Ctrl-D (Linux/macOS) or Ctrl-Z+Enter (Windows).{Style.RESET_ALL}")
    return sys.stdin.read()

def _read_code_from_prompt() -> str:
    print(f"{Fore.CYAN}Enter source code (end with a single line containing only 'END'):{Style.RESET_ALL}")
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
    print(f"{Fore.GREEN}Setup: framework-translator{Style.RESET_ALL}")
    username = args.username or input(f"{Fore.CYAN}Choose a username: {Style.RESET_ALL}").strip()
    if not username:
        print(f"{Fore.RED}Username is required.{Style.RESET_ALL}", file=sys.stderr)
        return 1
    pwd = args.password or getpass(f"{Fore.CYAN}Choose a password: {Style.RESET_ALL}")
    confirm = getpass(f"{Fore.CYAN}Confirm password: {Style.RESET_ALL}")
    if not pwd or pwd != confirm:
        print(f"{Fore.RED}Passwords do not match or empty.{Style.RESET_ALL}", file=sys.stderr)
        return 1
    key = args.api_key or getpass(f"{Fore.CYAN}OpenAI API key: {Style.RESET_ALL}")
    if not key:
        print(f"{Fore.RED}No API key provided.{Style.RESET_ALL}", file=sys.stderr)
        return 1
    project_id = args.gcp_project_id or input(f"{Fore.CYAN}GCP Project ID for Firestore (optional, Enter to skip): {Style.RESET_ALL}").strip() or None
    if args.model:
        set_model_id(args.model)

    set_username(username)
    set_password(pwd)
    set_api_key(key)
    if project_id:
        set_gcp_project_id(project_id)

    cfg = load_config()
    print(f"{Fore.GREEN}Configuration saved locally.{Style.RESET_ALL}")
    if "model" in cfg:
        print(f"{Fore.YELLOW}Default model: {cfg['model']}{Style.RESET_ALL}")

    uploaded = False
    if project_id:
        print(f"{Fore.CYAN}Uploading user document to Firestore...{Style.RESET_ALL}")
        uploaded = push_user_to_firestore(cfg)
        if uploaded:
            print(f"{Fore.GREEN}User document uploaded to Firestore.{Style.RESET_ALL}")
        else:
            print(f"{Fore.RED}Failed to upload to Firestore. Check credentials and GOOGLE_APPLICATION_CREDENTIALS.{Style.RESET_ALL}", file=sys.stderr)
    else:
        print(f"{Fore.YELLOW}Skipped Firestore upload (no GCP Project ID).{Style.RESET_ALL}")
    return 0

def cmd_translate(args: argparse.Namespace) -> int:
    cfg = load_config()
    api_key = get_api_key(cfg)

    # Dialogue for missing inputs
    target_framework = args.target_framework or input(f"{Fore.CYAN}Target framework (e.g., pytorch, tensorflow): {Style.RESET_ALL}").strip()
    if not target_framework:
        print(f"{Fore.RED}Target framework is required.{Style.RESET_ALL}", file=sys.stderr)
        return 1
    source_framework = args.source_framework
    if source_framework is None:
        src_in = input(f"{Fore.CYAN}Source framework (Enter to let the model infer): {Style.RESET_ALL}").strip()
        source_framework = src_in or None

    language = args.language or "python"
    if not args.language:
        lang_in = input(f"{Fore.CYAN}Language [{language}]: {Style.RESET_ALL}").strip().lower()
        if lang_in:
            language = lang_in

    group = args.group or "ml"
    if not args.group:
        grp_in = input(f"{Fore.CYAN}Framework group [{group}]: {Style.RESET_ALL}").strip().lower()
        if grp_in:
            group = grp_in

    reasoning = args.reasoning or "low"
    if not args.reasoning:
        rsn_in = input(f"{Fore.CYAN}Reasoning level [minimal/low/medium/high] (default {reasoning}): {Style.RESET_ALL}").strip().lower()
        if rsn_in in {"minimal", "low", "medium", "high"}:
            reasoning = rsn_in

    # Choose input method if not provided
    code: str
    if args.file:
        try:
            with open(args.file, "r", encoding="utf-8") as f:
                code = f.read()
        except Exception as e:
            print(f"{Fore.RED}Failed to read file: {e}{Style.RESET_ALL}", file=sys.stderr)
            return 1
    elif args.stdin:
        code = _read_code_from_stdin()
    else:
        print(f"{Fore.CYAN}Provide source code via one of the options:{Style.RESET_ALL}")
        print(f"{Fore.CYAN}1){Style.RESET_ALL} Paste (end with 'END' on its own line)")
        print(f"{Fore.CYAN}2){Style.RESET_ALL} File path")
        choice = input(f"{Fore.CYAN}Select [1/2]: {Style.RESET_ALL}").strip()
        if choice == "2":
            path = input(f"{Fore.CYAN}Enter file path: {Style.RESET_ALL}").strip()
            try:
                with open(path, "r", encoding="utf-8") as f:
                    code = f.read()
            except Exception as e:
                print(f"{Fore.RED}Failed to read file: {e}{Style.RESET_ALL}", file=sys.stderr)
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
    print(f"{Fore.YELLOW}Using model: {model_id}{Style.RESET_ALL}")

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
        print(f"{Fore.RED}Translation failed: {e}{Style.RESET_ALL}", file=sys.stderr)
        return 2

def main(argv: Optional[list[str]] = None) -> int:
    global Fore, Style
    try:
        from colorama import Fore as _Fore, Style as _Style, init
        Fore = _Fore
        Style = _Style
        init(autoreset=True)
    except ImportError:
        Fore = type('Fore', (), {'GREEN': '', 'CYAN': '', 'RED': '', 'YELLOW': ''})()
        Style = type('Style', (), {'RESET_ALL': ''})()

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
