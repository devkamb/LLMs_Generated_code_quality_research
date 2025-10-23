import pandas as pd

df = pd.read_csv("reports/prompt_stats.csv")

# group by prompt type + model
g = df.groupby(["prompt_type","model"]).agg(
    total_runs = ("prompt_id","count"),
    success_rate = ("run_success","mean"),
    correctness = ("output_match","mean"),
    cleanliness = ("clean_code","mean"),
    avg_time = ("time_s","mean"),
    avg_tokens = ("tokens","mean")
).reset_index()

# convert 0-1 rates → %
for c in ["success_rate","correctness","cleanliness"]:
    g[c] = (g[c]*100).round(1)

g["overall_score"] = ((g["success_rate"]+g["correctness"]+g["cleanliness"])/3 / g["avg_time"]).round(2)
g.to_csv("reports/prompt_summary.csv",index=False)
print(g)