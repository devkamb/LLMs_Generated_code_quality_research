import os, sys, requests, json
API = "https://api.openai.com/v1"
KEY = os.environ["OPENAI_API_KEY"]

job_id = (sys.argv[1] if len(sys.argv) > 1 else "").strip()
if not job_id:
    print("Usage: python check_finetune_status.py <job_id>")
    sys.exit(1)

h = {"Authorization": f"Bearer {KEY}"}
r = requests.get(f"{API}/fine_tuning/jobs/{job_id}", headers=h)
print(json.dumps(r.json(), indent=2))

# Optional: show recent events (progress log)
e = requests.get(f"{API}/fine_tuning/jobs/{job_id}/events?limit=20", headers=h)
print("\n=== recent events ===")
for evt in e.json().get("data", []):
    print(evt.get("created_at"), "-", evt.get("message"))