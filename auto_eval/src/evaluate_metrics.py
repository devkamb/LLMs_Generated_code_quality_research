import os, json
from difflib import SequenceMatcher

def compute_success_rate(results):
    total = len(results)
    success = sum(1 for r in results if r["status"] == "success")
    return round(success / total, 3) if total else 0

def average_runtime(results):
    valid = [r["runtime"] for r in results if r["status"] == "success"]
    return round(sum(valid) / len(valid), 3) if valid else None

def structural_similarity(code_a, code_b):
    return round(SequenceMatcher(None, code_a, code_b).ratio(), 3)

def evaluate_all(results):
    """Combine metrics into a dictionary summary."""
    return {
        "success_rate": compute_success_rate(results),
        "avg_runtime": average_runtime(results)
    }

if __name__ == "__main__":
    with open("../results/run_results.json") as f:
        data = json.load(f)
    print(evaluate_all(data))