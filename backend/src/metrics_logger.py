# backend/src/metrics_logger.py
import csv, os, time
TEMPLATE_COLS = [
    "dataset","sample_id","task","model","mode","prompt_id","prompt_label",
    "temperature","max_tokens","eval_metric","score","passed","latency_ms",
    "input_tokens","output_tokens","cost_usd","timestamp"
]

def _ensure_header(path="results.csv"):
    exists = os.path.exists(path)
    if not exists:
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(TEMPLATE_COLS)

def log_result(
    dataset, sample_id, task, model, mode, prompt_id, prompt_label,
    temperature, max_tokens, eval_metric, score, passed,
    latency_ms, input_tokens, output_tokens, cost_usd,
    path="results.csv"
):
    _ensure_header(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            dataset, sample_id, task, model, mode, prompt_id, prompt_label,
            temperature, max_tokens, eval_metric, score, int(bool(passed)),
            int(latency_ms), int(input_tokens), int(output_tokens), float(cost_usd),
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        ])