# backend/src/peval/make_prompt_grid.py
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
CSV = REPORTS / "prompt_stats.csv"

def load_and_clean(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Normalize columns
    df["prompt_type"] = df["prompt_type"].astype(str)
    df["model"] = df["model"].astype(str)
    df["direction"] = df["direction"].astype(str)
    df["output_match"] = df["output_match"].fillna(0).astype(int)
    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce").fillna(0.0)
    return df

def plot_time_bar(df: pd.DataFrame, out: Path):
    g = (df.groupby(["direction","prompt_type","model"])["time_s"]
           .mean().reset_index().sort_values("time_s"))
    if g.empty:
        return
    plt.figure(figsize=(14,6))
    labels = [f"{r['prompt_type']}\n{r['model'].split('/')[-1]}" for _,r in g.iterrows()]
    plt.bar(labels, g["time_s"])
    plt.title("Average Response Time by Prompt × Model")
    plt.ylabel("Avg Time (s)")
    plt.xticks(rotation=65, ha="right")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()

def plot_accuracy_heatmap(df: pd.DataFrame, out: Path):
    # accuracy by (prompt_type, model) — aggregate across directions in separate panels if you want
    pivot = (df.groupby(["prompt_type","model"])["output_match"]
               .mean().mul(100).unstack(fill_value=0))
    if pivot.empty:
        return
    plt.figure(figsize=(12,6))
    plt.imshow(pivot.values, aspect="auto", cmap="viridis")
    plt.colorbar(label="Accuracy (%)")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), [c.split("/")[-1] for c in pivot.columns], rotation=45, ha="right")
    # Annotate
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            plt.text(j, i, f"{pivot.values[i,j]:.1f}", ha="center", va="center", color="white", fontsize=10)
    plt.title("Prompt Type × Model — Real-World Accuracy (%)")
    plt.tight_layout()
    plt.savefig(out, dpi=140)
    plt.close()

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    if not CSV.exists():
        print(f"[WARN] {CSV} not found.")
        return
    df = load_and_clean(CSV)
    plot_time_bar(df, REPORTS / "prompt_time_bar.png")
    plot_accuracy_heatmap(df, REPORTS / "prompt_heatmap.png")
    print(f"[OK] Charts:\n - {REPORTS/'prompt_time_bar.png'}\n - {REPORTS/'prompt_heatmap.png'}")

if __name__ == "__main__":
    main()