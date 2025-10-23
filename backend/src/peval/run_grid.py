"""
Run the full grid = 6 models × (3 or 4) prompt styles on ONE source file.
This file stays inside backend/src/peval/ to match your repo structure.

Usage:
  python backend/src/peval/run_grid.py examples/pytorch_snip.py --styles zero-shot few-shot detailed
"""
import sys, subprocess, itertools
from pathlib import Path

MODELS = [
    "openai/o3",
    "openai/o4-mini",
    "mistralai/mixtral-8x7b-instruct",
    "deepseek/deepseek-chat",
    "meta-llama/llama-3.1-70b-instruct",
]
DEFAULT_STYLES = ["zero-shot","few-shot","detailed"]  # add "rationale" if you want

THIS_DIR = Path(__file__).resolve().parent
RUN_TRANSLATE = THIS_DIR / "run_translate.py"

def main():
    if len(sys.argv) < 2:
        print("Usage: python backend/src/peval/run_grid.py <src_py_file> [--styles s1 s2 ...]")
        sys.exit(1)
    src = sys.argv[1]
    styles = DEFAULT_STYLES
    if "--styles" in sys.argv:
        i = sys.argv.index("--styles")
        styles = sys.argv[i+1:]

    for m, s in itertools.product(MODELS, styles):
        cmd = [
        sys.executable, str(RUN_TRANSLATE),
        "--model", m,
        "--prompt-style", s,
        "--src", src,
        "--src-fw", "PyTorch", "--dst-fw", "JAX",
    ]
    print(">>>", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        # Keep going; the child already logged the API_ERROR row
        print(f"[WARN] Subprocess failed for {m} × {s}. Continuing…")
        continue

if __name__ == "__main__":
    main()