
"""
Usage:
  1) Ensure metrics_logger.py is in backend/src/metrics_logger.py
  2) Run:  python results_quickstart.py
  3) Then run:  python plot_results.py
This writes a few example rows to results.csv using the exact schema.
Replace the "FAKE_*" variables with your real values when ready.
"""
import random, time
from pathlib import Path

# Import your logger from your repo structure
try:
    from backend.src.metrics_logger import log_result
except Exception as e:
    raise SystemExit(f"Couldn't import logger: {e}. Make sure it's at backend/src/metrics_logger.py")

DATASET = "kernelbench-21-40"
TASK = "code-translate"
MODE = "live"

PROMPTS = [
    ("P1", "Direct Answer"),
    ("P2", "CoT Lite"),
    ("P3", "Error-Aware"),
]

MODELS = ["gpt-4o-mini", "o3"]

# Simulate 6 samples with pseudo metrics
samples = [{"id": sid} for sid in [21,22,23,24,25,26]]

def fake_call(model, prompt):
    # Pretend to do work and return "metrics".
    start = time.time()
    time.sleep(0.05 + random.random()*0.05)
    latency_ms = int((time.time() - start) * 1000)
    # Make "o3" slightly better and more costly
    base = 0.65 if model == "gpt-4o-mini" else 0.8
    acc = 1 if random.random() < base + (0.04 if "CoT" in prompt else 0) else 0
    input_tokens = random.randint(180, 260)
    output_tokens = random.randint(120, 240)
    cost_usd = round((input_tokens + output_tokens) * (0.000005 if model=="gpt-4o-mini" else 0.00001), 4)
    return acc, latency_ms, input_tokens, output_tokens, cost_usd

for sample in samples:
    sid = sample["id"]
    for model_name in MODELS:
        for prompt_id, prompt_label in PROMPTS:
            passed, latency_ms, in_toks, out_toks, cost = fake_call(model_name, prompt_label)
            log_result(
                dataset=DATASET, sample_id=sid, task=TASK,
                model=model_name, mode=MODE,
                prompt_id=prompt_id, prompt_label=prompt_label,
                temperature=0.2, max_tokens=512,
                eval_metric="pass@1", score=passed, passed=passed,
                latency_ms=latency_ms, input_tokens=in_toks, output_tokens=out_toks, cost_usd=cost,
                path="results.csv"
            )
print("Wrote demo rows to results.csv")
