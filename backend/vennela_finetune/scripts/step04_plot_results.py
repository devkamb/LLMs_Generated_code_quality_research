#!/usr/bin/env python3
import json, argparse
from pathlib import Path
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["pt2jax","pt2tf"], default="pt2jax")
args = ap.parse_args()

REPORTS = Path(f"backend/vennela_finetune/reports/{args.task}")
SUMMARY = REPORTS / "latest_summary.json"
PNG = REPORTS / "vennela_ft_stats.png"

with open(SUMMARY,"r") as f:
    s = json.load(f)

labels = ["syntax_rate","avg_char_overlap"]
base = [s["base"][k] for k in labels]
ft   = [s["ft"][k] for k in labels]

x = range(len(labels))
plt.figure(figsize=(8,6))
plt.bar([i-0.15 for i in x], base, width=0.3, label="Base")
plt.bar([i+0.15 for i in x], ft, width=0.3, label="Fine-tuned")
plt.xticks(list(x), labels, fontsize=14)
plt.title(f"{args.task.upper()} Fine-tune Results (Vennela)", fontsize=18)
plt.ylim(0,1.05)
plt.legend()
plt.tight_layout()
plt.savefig(PNG, dpi=200)
print("🖼️ Chart saved:", PNG)