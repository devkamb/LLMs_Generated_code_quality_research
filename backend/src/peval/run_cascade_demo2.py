# backend/src/peval/run_cascade_demo2.py
from __future__ import annotations
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DIR = ROOT / "sample_code"
SAMPLES = [f"example_sample_code_{i}.py" for i in range(1, 11)]
STYLES  = ["few-shot", "guided-few-shot"]
CHEAP_MODELS = ["deepseek/deepseek-chat", "openai/o4-mini"]
STRONG_MODEL = "openai/o3"
DIRS = ["JAX"]   # instead of ["JAX", "TensorFlow"]

def sh(cmd: list[str]):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def run():
    # Round A: cheap pass
    for DIR in DIRS:
        for STYLE in STYLES:
            for M in CHEAP_MODELS:
                for s in SAMPLES:
                    sh([sys.executable, str(ROOT/"src"/"peval"/"run_translate.py"),
                        "--model", M, "--prompt-style", STYLE,
                        "--src", str(SAMPLE_DIR/s),
                        "--src-fw", "PyTorch", "--dst-fw", DIR,
                        "--k","3","--temps","0.1","0.4","0.8","--repair","2"])

    # Round B: strong model (single pass K=3)
    for DIR in DIRS:
        for STYLE in STYLES:
            for s in SAMPLES:
                sh([sys.executable, str(ROOT/"src"/"peval"/"run_translate.py"),
                    "--model", STRONG_MODEL, "--prompt-style", STYLE,
                    "--src", str(SAMPLE_DIR/s),
                    "--src-fw", "PyTorch", "--dst-fw", DIR,
                    "--k","3","--temps","0.1","0.4","0.8","--repair","2"])

    # Charts
    sh([sys.executable, str(ROOT/"src"/"peval"/"make_prompt_grid.py")])

if __name__ == "__main__":
    run()