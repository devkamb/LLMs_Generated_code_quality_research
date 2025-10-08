# backend/src/prompt_report.py
import pandas as pd
from pathlib import Path

def generate_prompt_report():
    """Reads the prompt evaluation CSV and finds the best-performing prompt."""
    results_path = Path(__file__).resolve().parent.parent / "results" / "prompt_eval.csv"
    if not results_path.exists():
        print("❌ No results file found. Run prompt_run.py first.")
        return

    df = pd.read_csv(results_path)
    if df.empty:
        print("❌ prompt_eval.csv is empty — run the model before generating a report.")
        return

    # Calculate mean score for each prompt
    summary = df.groupby("prompt")["score"].mean().sort_values(ascending=False)
    print("\n=== Prompt Evaluation Summary ===")
    print(summary)

    # Pick the best one
    best_prompt = summary.idxmax()
    print(f"\n🏆 Best overall prompt: {best_prompt}")

    # Copy the winning prompt file to best_prompt.yaml
    prompts_dir = Path(__file__).resolve().parent.parent / "prompts"
    best_src = prompts_dir / best_prompt
    best_dst = prompts_dir / "best_prompt.yaml"

    if best_src.exists():
        best_dst.write_text(best_src.read_text())
        print(f"✅ Saved best prompt as: {best_dst.name}")
    else:
        print(f"⚠️ Could not find file {best_src}")

if __name__ == "__main__":
    generate_prompt_report()
