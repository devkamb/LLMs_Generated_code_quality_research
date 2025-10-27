#!/usr/bin/env python3
"""
End-to-end runner for Vennela fine-tuning pipeline.
Supports multiple translation tasks (pt2jax, pt2tf) and
teacher–student fine-tuning.

Usage:
  source .venv/bin/activate
  export OPENAI_API_KEY=...
  python backend/vennela_finetune/scripts/run_end_to_end.py \
    --task pt2jax --max 300 --base gpt-4o-mini-2024-07-18
"""

import os, sys, json, time, subprocess, argparse, pathlib, requests

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = ROOT / "vennela_finetune"
API = "https://api.openai.com/v1"
KEY = os.environ.get("OPENAI_API_KEY")
if not KEY:
    sys.exit("❌ Set OPENAI_API_KEY first")

# map task modules dynamically
from pathlib import Path
PKG_PATH = Path(__file__).resolve().parents[1]
TASK_BOOT = {
    "pt2jax": PKG_PATH / "tasks/pt2jax/bootstrap.py",
    "pt2tf":  PKG_PATH / "tasks/pt2tf/bootstrap.py",
}
TASK_EVAL = {
    "pt2jax": PKG_PATH / "tasks/pt2jax/eval.py",
    "pt2tf":  PKG_PATH / "tasks/pt2tf/eval.py",
}
REPORTS = PKG / "reports"

def run(*args, env=None):
    print("➤", " ".join(map(str, args)))
    r = subprocess.run(list(map(str, args)), env=env)
    if r.returncode != 0:
        sys.exit(f"❌ command failed: {' '.join(map(str, args))}")

def bootstrap(max_examples, bootstrap_model, task):
    env = os.environ.copy()
    env["BOOTSTRAP_MAX"] = str(max_examples)
    env["BOOTSTRAP_MODEL"] = bootstrap_model
    print(f"📦 Building dataset (task={task}, model={bootstrap_model}, max={max_examples})")
    run("python", str(TASK_BOOT[task]), env=env)
    data_dir = PKG / "data" / task
    tr, vl = data_dir / "train.jsonl", data_dir / "val.jsonl"
    if not tr.exists() or tr.stat().st_size == 0:
        sys.exit("❌ train.jsonl missing/empty")
    if not vl.exists() or vl.stat().st_size == 0:
        sys.exit("❌ val.jsonl missing/empty")
    print("✅ Dataset ready:", tr, vl)

def upload_and_ft(base_model, task):
    data_dir = PKG / "data" / task
    headers = {"Authorization": f"Bearer {KEY}"}

    print("⬆️ Uploading training JSONL…")
    with open(data_dir / "train.jsonl", "rb") as fh:
        r = requests.post(f"{API}/files",
                          headers=headers,
                          data={"purpose": "fine-tune"},
                          files={"file": ("train.jsonl", fh, "application/jsonl")})
    j = r.json()
    file_id = j.get("id")
    if not file_id:
        print(json.dumps(j, indent=2))
        sys.exit("❌ upload failed (no file id)")
    print("✅ Uploaded file_id:", file_id)

    payload = {"training_file": file_id, "model": base_model}
    print("🚀 Starting fine-tune job on", base_model)
    r2 = requests.post(f"{API}/fine_tuning/jobs",
                       headers={**headers, "Content-Type": "application/json"},
                       data=json.dumps(payload))
    j2 = r2.json()
    err = j2.get("error")
    if err:
        print(json.dumps(j2, indent=2))
        sys.exit("❌ fine-tune creation failed")
    job_id = j2.get("id")
    print("✅ Fine-tune job:", job_id)
    return job_id

def poll_until_done(job_id):
    print("⏳ Polling job status:", job_id)
    headers = {"Authorization": f"Bearer {KEY}"}
    while True:
        j = requests.get(f"{API}/fine_tuning/jobs/{job_id}", headers=headers).json()
        status = j.get("status")
        print("status:", status)
        if status in {"succeeded", "failed", "cancelled"}:
            print(json.dumps(j, indent=2))
            if status != "succeeded":
                sys.exit(f"❌ job ended with status={status}")
            mid = j.get("fine_tuned_model")
            if not mid:
                sys.exit("❌ succeeded but no fine_tuned_model id")
            print("✅ MODEL ID:", mid)
            return mid
        time.sleep(10)

def evaluate(model_id, task):
    env = os.environ.copy()
    env["FT_MODEL"] = model_id
    print("🧪 Evaluating…")
    run("python", str(TASK_EVAL[task]), env=env)
    print("📈 Plotting…")
    run("python", str(PKG / "scripts" / "step04_plot_results.py"), env=env)
    print("✅ Reports in:", REPORTS / task)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["pt2jax", "pt2tf"], default="pt2jax",
                    help="which translation task to run")
    ap.add_argument("--max", type=int, default=100, help="how many pairs to generate")
    ap.add_argument("--teacher", default="gpt-4.1-2025-04-14",
                    help="teacher model to generate targets")
    ap.add_argument("--base", default="gpt-4o-mini-2024-07-18",
                    help="base model to fine-tune")
    args = ap.parse_args()

    print(f"\n🎯 TASK = {args.task} | TEACHER = {args.teacher} | STUDENT = {args.base}\n")

    bootstrap(args.max, args.teacher, args.task)
    job = upload_and_ft(args.base, args.task)
    mid = poll_until_done(job)
    evaluate(mid, args.task)

if __name__ == "__main__":
    main()