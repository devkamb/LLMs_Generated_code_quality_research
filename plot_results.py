
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results.csv")

# Aggregate: accuracy by model
acc = df.groupby("model")["passed"].mean().reset_index().sort_values("passed", ascending=False)
plt.figure()
plt.bar(acc["model"], acc["passed"] * 100)
plt.title("Accuracy (pass@1) by Model")
plt.ylabel("Accuracy (%)")
plt.xlabel("Model")
plt.tight_layout()
plt.savefig("chart_accuracy_by_model.png")
plt.close()

# Aggregate: accuracy by prompt (across models)
acc_p = df.groupby("prompt_label")["passed"].mean().reset_index().sort_values("passed", ascending=False)
plt.figure()
plt.bar(acc_p["prompt_label"], acc_p["passed"] * 100)
plt.title("Accuracy (pass@1) by Prompt Strategy")
plt.ylabel("Accuracy (%)")
plt.xlabel("Prompt Strategy")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig("chart_accuracy_by_prompt.png")
plt.close()

# Cost vs Accuracy scatter per (model,prompt)
group = df.groupby(["model","prompt_label"]).agg(
    accuracy=("passed","mean"),
    cost_usd=("cost_usd","mean"),
    latency_ms=("latency_ms","mean")
).reset_index()

plt.figure()
plt.scatter(group["cost_usd"], group["accuracy"]*100)
for _, r in group.iterrows():
    label = f'{r["model"][:8]} | {r["prompt_label"][:10]}'
    plt.annotate(label, (r["cost_usd"], r["accuracy"]*100), fontsize=8)
plt.title("Cost vs Accuracy (size not used)")
plt.xlabel("Avg Cost per Sample (USD)")
plt.ylabel("Accuracy (%)")
plt.tight_layout()
plt.savefig("chart_cost_vs_accuracy.png")
plt.close()

# Latency by model (ms)
lat = df.groupby("model")["latency_ms"].mean().reset_index().sort_values("latency_ms")
plt.figure()
plt.bar(lat["model"], lat["latency_ms"])
plt.title("Average Latency by Model")
plt.ylabel("Latency (ms)")
plt.xlabel("Model")
plt.tight_layout()
plt.savefig("chart_latency_by_model.png")
plt.close()

print("Charts saved: chart_accuracy_by_model.png, chart_accuracy_by_prompt.png, chart_cost_vs_accuracy.png, chart_latency_by_model.png")
