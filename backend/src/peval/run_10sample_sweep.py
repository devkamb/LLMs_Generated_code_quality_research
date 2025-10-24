from __future__ import annotations
import subprocess, sys, os
from pathlib import Path

# ---------- paths (FIXED) ----------
# This file lives at: backend/src/peval/run_10sample_sweep.py
# parents[0]=peval, [1]=src, [2]=backend, [3]=repo root
REPO_ROOT = Path(__file__).resolve().parents[3]
BACKEND   = Path(__file__).resolve().parents[2]
SRC       = BACKEND / "src" / "peval"
SAMPLE_DIR= BACKEND / "sample_code"
REPORTS   = BACKEND / "reports"
CSV       = REPORTS / "prompt_stats.csv"

# ---------- config ----------
SAMPLES = [f"example_sample_code_{i}.py" for i in range(1, 11)]
MODELS  = ["openai/o3", "deepseek/deepseek-chat"]   # focus on best 2
PROMPT  = "few-shot"

# pass@K + repair (tuned)
K      = 8
TEMPS  = ["0.1","0.2","0.4","0.6","0.8","1.0","1.2","1.4"]
REPAIR = 3

def sh(cmd: list[str]):
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True)

def main():
    # show where we are running
    print(f"[i] REPO_ROOT  : {REPO_ROOT}")
    print(f"[i] BACKEND    : {BACKEND}")
    print(f"[i] SAMPLE_DIR : {SAMPLE_DIR}")
    print(f"[i] REPORTS    : {REPORTS}")

    # Safety: route OpenRouter key to OpenAI SDK var if needed
    if not os.getenv("OPENAI_API_KEY") and os.getenv("OPENROUTER_API_KEY"):
        os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY")

    REPORTS.mkdir(parents=True, exist_ok=True)

    # Optional: start fresh each sweep to avoid mixing old rows
    if "--fresh" in sys.argv and CSV.exists():
        CSV.unlink()
        print(f"[OK] Removed old {CSV}")

    # Check samples exist
    missing = []
    for fname in SAMPLES:
        if not (SAMPLE_DIR / fname).exists():
            missing.append(fname)
    if missing:
        print("[WARN] Missing sample files:")
        for f in missing:
            print("       -", SAMPLE_DIR / f)
        print("       Create them first, then rerun.")
        # continue anyway (will skip each missing file)
    else:
        print("[OK] All sample files present.")

    # Loop samples × models
    for m in MODELS:
        for fname in SAMPLES:
            src_path = SAMPLE_DIR / fname
            if not src_path.exists():
                print(f"[WARN] Missing {src_path}, skipping.")
                continue
            cmd = [
                sys.executable, str(SRC / "run_translate.py"),
                "--model", m,
                "--prompt-style", PROMPT,
                "--src", str(src_path),
                "--src-fw", "PyTorch", "--dst-fw", "JAX",
                "--k", str(K), "--temps", *TEMPS, "--repair", str(REPAIR),
                "--log", str(CSV),
            ]
            try:
                sh(cmd)
            except subprocess.CalledProcessError as e:
                print(f"[ERR] {m} {fname}: {e}")

    # Rebuild summary + charts (no model calls)
    try:
        sh([sys.executable, str(SRC / "make_prompt_grid.py")])
    except subprocess.CalledProcessError as e:
        print(f"[ERR] make_prompt_grid.py failed: {e}")
        print(f"      Expected at: {SRC / 'make_prompt_grid.py'}")
        return

    print("\n[OK] Sweep complete.")
    print(f"  CSV   : {CSV}")
    print(f"  Chart : {REPORTS/'prompt_heatmap.png'}")
    print(f"  Chart : {REPORTS/'prompt_time_bar.png'}")

if __name__ == "__main__":
    main()