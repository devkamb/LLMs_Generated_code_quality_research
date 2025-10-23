# backend/vennela_finetune/scripts/step04_plot_results.py
import json, pathlib
import matplotlib.pyplot as plt

BASE = pathlib.Path("backend/vennela_finetune")
REPORTS = BASE / "reports/pt2jax"
SUM = REPORTS / "latest_summary.json"

if not SUM.exists() or not SUM.read_text().strip():
    raise SystemExit(f"❌ Summary not found or empty: {SUM}. Run step03 first.")

data = json.loads(SUM.read_text())
labels = ["syntax_rate", "avg_char_overlap"]
base = [data["base"][k] for k in labels]
ft   = [data["ft"][k] for k in labels]

x = range(len(labels))
plt.bar([i-0.2 for i in x], base, width=0.4, label="Base")
plt.bar([i+0.2 for i in x], ft,   width=0.4, label="Fine-tuned")
plt.xticks(list(x), labels)
plt.title("PyTorch → JAX Fine-tune Results (Vennela)")
plt.legend()
plt.tight_layout()
out = REPORTS / "vennela_ft_stats.png"
plt.savefig(out, dpi=200)
print(f"🖼️ Chart saved: {out}")