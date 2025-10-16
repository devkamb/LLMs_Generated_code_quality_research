import os, json, argparse, re
from pathlib import Path

SYSTEM_DEFAULT = "You are a careful code translation assistant. Prefer clarity and correctness."

def normalize_text(s:str)->str:
    if s is None: return ""
    s = s.replace("\r\n","\n").strip()
    s = re.sub(r"\s+\n", "\n", s)
    return s

def to_chat_record(sys, user, assistant):
    return {"messages":[
        {"role":"system","content": sys or SYSTEM_DEFAULT},
        {"role":"user","content": normalize_text(user)},
        {"role":"assistant","content": normalize_text(assistant)}
    ]}

def guess_pairs_from_json(obj):
    """
    Try common field names to extract (user, assistant). Extend as needed.
    """
    user = obj.get("user") or obj.get("prompt") or obj.get("question") or obj.get("input")
    assistant = obj.get("assistant") or obj.get("response") or obj.get("answer") or obj.get("output")
    sysm = obj.get("system") or obj.get("system_prompt")
    if user and assistant:
        return to_chat_record(sysm, user, assistant)
    return None

def handle_jsonl(fp:Path, out:list):
    for ln, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        line=line.strip()
        if not line: continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        rec = guess_pairs_from_json(obj)
        if rec: out.append(rec)

def handle_json(fp:Path, out:list):
    try:
        data = json.loads(fp.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return
    if isinstance(data, dict):
        rec = guess_pairs_from_json(data)
        if rec: out.append(rec)
        # also scan nested lists
        for k,v in data.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        rec = guess_pairs_from_json(item)
                        if rec: out.append(rec)
    elif isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                rec = guess_pairs_from_json(item)
                if rec: out.append(rec)

def iter_source(raw_dir:Path):
    for p in raw_dir.rglob("*"):
        if p.suffix.lower() in (".jsonl",".json"):
            yield p

def main(args):
    raw_dir, out_dir = Path(args.in_), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_fp = out_dir/"train_sft.jsonl"
    val_fp   = out_dir/"val_sft.jsonl"
    rows = []

    if not raw_dir.exists():
        print(f"[WARN] Input dir not found: {raw_dir}")
        return

    for p in iter_source(raw_dir):
        if p.suffix == ".jsonl":
            handle_jsonl(p, rows)
        elif p.suffix == ".json":
            handle_json(p, rows)

    # fallback: look for plain text logs
    # (lines starting with "USER:" and "ASSISTANT:" blocks)
    for p in raw_dir.rglob("*.log"):
        block = p.read_text(encoding="utf-8", errors="ignore")
        parts = re.split(r"^USER:\s*", block, flags=re.M)
        for part in parts:
            if not part.strip(): continue
            m = re.split(r"^ASSISTANT:\s*", part, maxsplit=1, flags=re.M)
            if len(m)==2:
                user, assistant = m[0], m[1]
                rows.append(to_chat_record(None, user, assistant))

    if not rows:
        print("[WARN] No pairs found. Ensure your raw data dir contains JSON/JSONL with 'user' and 'assistant' (or 'prompt'/'response') fields.")
        return

    # simple split: 10% val
    n_val = max(1, int(len(rows)*0.1))
    val, train = rows[:n_val], rows[n_val:]

    def dump_jsonl(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False)+"\n")

    dump_jsonl(train_fp, train)
    dump_jsonl(val_fp, val)
    print(f"[OK] Wrote {len(train)} train / {len(val)} val to {out_dir}")

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
