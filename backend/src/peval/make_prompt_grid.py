"""
Summarize prompt runs -> grid table + clean charts, saved into /reports.

Outputs:
- reports/prompt_grid_summary.csv
- reports/prompt_heatmap.png
- reports/prompt_time_bar.png

Run:
  python backend/src/peval/make_prompt_grid.py
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ---------- paths ----------
ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
CSV = REPORTS / "prompt_stats.csv"


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise SystemExit(f"Missing {csv_path}")

    df = pd.read_csv(csv_path)

    # Make sure required columns exist
    required = {
        "direction", "prompt_type", "model",
        "run_success", "output_match", "clean_code",
        "time_s", "tokens", "notes"
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_path} is missing columns: {sorted(missing)}")

    # Coerce numerics (API_ERROR rows may be blank strings)
    for c in ["run_success", "output_match", "clean_code"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    df["time_s"] = pd.to_numeric(df["time_s"], errors="coerce")
    df["tokens"] = pd.to_numeric(df["tokens"], errors="coerce")

    # Real-world accuracy (%): average of 3 pass/fail checks * 100
    df["prompt_quality"] = ((df["run_success"] + df["output_match"] + df["clean_code"]) / 3.0) * 100.0

    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    # Aggregate per (prompt_type, model)
    g = df.groupby(["prompt_type", "model"]).agg(
        success_rate=("run_success", "mean"),
        correctness=("output_match", "mean"),
        cleanliness=("clean_code", "mean"),
        avg_time=("time_s", "mean"),
        avg_tokens=("tokens", "mean"),
        prompt_quality=("prompt_quality", "mean"),
        runs=("model", "count"),
    ).reset_index()

    # Convert rates 0–1 -> %
    for c in ["success_rate", "correctness", "cleanliness", "prompt_quality"]:
        # If someone already stored as %, keep it
        if g[c].max() <= 1.0:
            g[c] = g[c] * 100.0

    # Round for presentation
    g["success_rate"] = g["success_rate"].round(1)
    g["correctness"] = g["correctness"].round(1)
    g["cleanliness"] = g["cleanliness"].round(1)
    g["prompt_quality"] = g["prompt_quality"].round(1)
    g["avg_time"] = g["avg_time"].round(2)
    g["avg_tokens"] = g["avg_tokens"].round(0)

    return g


def save_summary_csv(g: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(out_path, index=False)


def plot_heatmap(g: pd.DataFrame, out_path: Path) -> None:
    """
    Heatmap of real-world accuracy (%) with readable labels.
    Pure matplotlib (no seaborn).
    """
    pivot = g.pivot(index="prompt_type", columns="model", values="prompt_quality")

    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.values, aspect="auto")  # default colormap

    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=10)
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_yticklabels(pivot.index, fontsize=11)
    ax.set_title("Prompt Type × Model — Real-World Accuracy (%)", fontsize=14, pad=15)

    # Annotate cells
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            if pd.notna(val):
                # choose white/black text based on background luminance
                # simple threshold around mid-range of colormap
                color = "white" if (val >= (np.nanmin(pivot.values) + np.nanmax(pivot.values)) / 2.0) else "black"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=10, weight="bold", color=color)

    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_time_bar(g: pd.DataFrame, out_path: Path) -> None:
    """
    Bar chart of average response time by (prompt_type, model).
    Pure matplotlib (no seaborn).
    """
    # Keep only rows that have a time value
    gg = g.copy()
    gg = gg[~gg["avg_time"].isna()].reset_index(drop=True)
    if gg.empty:
        # Nothing to plot—just return
        return

    labels = [f"{p}\n{m}" for p, m in zip(gg["prompt_type"], gg["model"])]
    x = np.arange(len(gg))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, gg["avg_time"])  # default color
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("Avg Time (s)", fontsize=11)
    ax.set_title("Average Response Time by Prompt × Model", fontsize=14, pad=15)
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    df = load_and_clean(CSV)
    g = summarize(df)

    # Save summary table
    save_summary_csv(g, REPORTS / "prompt_grid_summary.csv")

    # Charts
    plot_heatmap(g, REPORTS / "prompt_heatmap.png")
    plot_time_bar(g, REPORTS / "prompt_time_bar.png")

    print(f"[OK] Wrote {REPORTS/'prompt_grid_summary.csv'}")
    print(f"[OK] Charts:")
    print(f"     - {REPORTS/'prompt_heatmap.png'}")
    print(f"     - {REPORTS/'prompt_time_bar.png'}")


if __name__ == "__main__":
    main()