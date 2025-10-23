import os, json, requests, pathlib, sys

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise SystemExit("Missing OPENAI_API_KEY")

HEADERS = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
TRAIN_JSONL = pathlib.Path("backend/vennela_finetune/data/pt2jax/train.jsonl")

if not TRAIN_JSONL.exists() or TRAIN_JSONL.stat().st_size == 0:
    raise SystemExit(f"Training file missing/empty: {TRAIN_JSONL}. Run step01 first.")

# sanity: print first line
first = TRAIN_JSONL.read_text(encoding="utf-8").splitlines()[:1]
print("First JSONL line preview:", first[0][:120] if first else "(none)")

print("⬆️  Uploading training file…", TRAIN_JSONL)
with open(TRAIN_JSONL, "rb") as fh:
    r = requests.post("https://api.openai.com/v1/files",
                      headers=HEADERS,
                      data={"purpose":"fine-tune"},
                      files={"file": (TRAIN_JSONL.name, fh, "application/jsonl")})
print("Upload status:", r.status_code)
try:
    j = r.json()
    print("Upload response:", json.dumps(j, indent=2))
except Exception:
    print("Raw:", r.text); sys.exit(1)

file_id = j.get("id")
if not file_id:
    raise SystemExit("❌ Upload failed (no file id). Check response above.")

payload = {"training_file": file_id, "model": "gpt-4o-mini-2024-07-18"}
print("🚀 Starting fine-tune job…")
r2 = requests.post("https://api.openai.com/v1/fine_tuning/jobs",
                   headers={**HEADERS, "Content-Type":"application/json"},
                   data=json.dumps(payload))
print("Response:", json.dumps(r2.json(), indent=2))