import sys, subprocess, itertools
from pathlib import Path

MODELS = [
    "openai/o3",
    "openai/o4-mini",
    "anthropic/claude-3.7-sonnet",
    "deepseek/deepseek-chat",
    "mistralai/mixtral-8x7b-instruct",
]

PROMPTS = ["zero-shot", "few-shot", "detailed"]  # << all three

RUN_TRANSLATE = Path(__file__).with_name("run_translate.py")

def main():
    if len(sys.argv) < 2:
        print("Usage: python backend/src/peval/run_grid.py <src_py_file>")
        sys.exit(1)
    src = sys.argv[1]

    for model, style in itertools.product(MODELS, PROMPTS):
        cmd = [
            sys.executable, str(RUN_TRANSLATE),
            "--model", model,
            "--prompt-style", style,
            "--src", src,
            "--src-fw", "PyTorch", "--dst-fw", "JAX",
            "--k", "3", "--temps", "0.2", "0.4", "0.6", "--repair", "2",  # pass@K + repair
        ]
        print(">>>", " ".join(cmd))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            print(f"[WARN] failed: {model} × {style} — logged as API_ERROR, continuing…")
            continue

if __name__ == "__main__":
    main()