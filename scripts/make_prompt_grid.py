import pandas as pd, matplotlib.pyplot as plt, seaborn as sns

df = pd.read_csv("reports/prompt_stats.csv")

# Compute per-run Prompt Quality (accuracy)
df["prompt_quality"] = ((df["run_success"] + df["output_match"] + df["clean_code"]) / 3) * 100

# Aggregate across runs (if you did multiple per combo)
g = df.groupby(["prompt_type","model"]).agg(
    success_rate=("run_success","mean"),
    correctness=("output_match","mean"),
    cleanliness=("clean_code","mean"),
    avg_time=("time_s","mean"),
    avg_tokens=("tokens","mean"),
    prompt_quality=("prompt_quality","mean")
).reset_index()

# Convert rates 0–1 → %
for c in ["success_rate","correctness","cleanliness"]:
    g[c] = (g[c]*100).round(1)

g.round(2).to_csv("reports/prompt_grid_summary.csv",index=False)
print(g)

# --- Heatmap of real-world performance ---
pivot = g.pivot(index="prompt_type", columns="model", values="prompt_quality")
plt.figure(figsize=(6,4))
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu")
plt.title("Prompt Type × Model – Real-World Accuracy (%)")
plt.tight_layout()
plt.savefig("reports/prompt_heatmap.png", dpi=300)

# --- Bar chart for efficiency ---
plt.figure(figsize=(6,4))
sns.barplot(data=g, x="prompt_type", y="avg_time", hue="model")
plt.title("Average Response Time (s) by Prompt Type and Model")
plt.ylabel("Avg Time (s)")
plt.tight_layout()
plt.savefig("reports/prompt_time_bar.png", dpi=300)
print("Charts saved to reports/")