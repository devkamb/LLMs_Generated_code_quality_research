#!/usr/bin/env python3
import os, json, argparse, subprocess, datetime
from pathlib import Path

def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).decode().strip()
    except Exception:
        return "unknown"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--level", required=True)           # level_1 / level_2 / level_3
    ap.add_argument("--mode", required=True)            # baseline / autorefine / compare
    ap.add_argument("--limit", type=int, required=True) # number of samples
    ap.add_argument("--prompt_tag", default="baseline") # your prompt variant label
    ap.add_argument("--translate_model_env", default="TRANSLATE_MODEL")
    ap.add_argument("--autorefine_mode", default="")    # failed / all / ""
    ap.add_argument("--before_json", default="")        # for compare runs
    ap.add_argument("--after_json", default="")
    args = ap.parse_args()

    meta = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d-%Hh%M"),
        "git_commit": git_rev(),
        "level": args.level,
        "mode": args.mode,
        "limit": args.limit,
        "prompt_tag": args.prompt_tag,
        "model": os.getenv(args.translate_model_env, "gpt-4o-mini"),
        "autorefine_mode": args.autorefine_mode or None,
        "before_json": args.before_json or None,
        "after_json": args.after_json or None,
        "env": {
            "python": os.getenv("PYTHON", ""),
            "translate_model_env": args.translate_model_env
        }
    }
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"✓ wrote {outdir/'run_meta.json'}")