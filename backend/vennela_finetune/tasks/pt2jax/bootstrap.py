#!/usr/bin/env python3
import os, json, random, re, time
from pathlib import Path
from datasets import load_dataset
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "vennela_finetune" / "data" / "pt2tf"
DATA.mkdir(parents=True, exist_ok=True)

TRAIN = DATA / "train.jsonl"
VAL   = DATA / "val.jsonl"

BOOTSTRAP_MAX = int(os.getenv("BOOTSTRAP_MAX", "300"))
BOOTSTRAP_MODEL = os.getenv("BOOTSTRAP_MODEL", "gpt-4.1-2025-04-14")
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

SYS = ("You are a precise code translator. Convert PyTorch to TensorFlow/Keras. "
       "Prefer tf.keras layers and `import tensorflow as tf`. Return only code.")

def extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text or "", flags=re.S)
    return (m[0] if m else (text or "")).strip()

def is_torch(code: str) -> bool:
    s=(code or "").lower()
    return "import torch" in s or "torch." in s

def looks_tf(py: str) -> bool:
    s=(py or "").lower()
    if "import torch" in s or "torch." in s: return False
    return "import tensorflow as tf" in s or "from tensorflow" in s or "tf." in s

def translate(pt_code: str) -> str:
    r = client.chat.completions.create(
        model=BOOTSTRAP_MODEL,
        messages=[{"role":"system","content":SYS},
                  {"role":"user","content":pt_code}],
        temperature=0,
    )
    out = extract_code(r.choices[0].message.content)
    if not looks_tf(out):
        r2 = client.chat.completions.create(
            model=BOOTSTRAP_MODEL,
            messages=[{"role":"system","content":SYS + " Ensure you import tensorflow as tf."},
                      {"role":"user","content":pt_code}],
            temperature=0,
        )
        out = extract_code(r2.choices[0].message.content)
    return out

def main():
    print(f"📦 PT→TF bootstrap (max={BOOTSTRAP_MAX}, model={BOOTSTRAP_MODEL})")
    all_codes=[]
    for split in ["level_1","level_2","level_3","level_4"]:
        ds = load_dataset("ScalingIntelligence/KernelBench", split=split)
        for ex in ds:
            code = ex.get("code") or ""
            if is_torch(code): all_codes.append(code)
    random.shuffle(all_codes)
    base = all_codes[:BOOTSTRAP_MAX]
    print(f"🧠 collected {len(base)} pytorch kernels")

    pairs=[]
    for i, pt in enumerate(base, 1):
        if i==1 or i%10==0: print(f"… translating {i}/{len(base)}")
        tf = translate(pt)
        pairs.append({
            "messages":[
                {"role":"system","content":"[TASK=PT2TF] Convert PyTorch to TensorFlow/Keras."},
                {"role":"user","content":pt},
                {"role":"assistant","content":tf}
            ]
        })
        time.sleep(0.05)

    k = max(16, int(0.2*len(pairs)))
    train, val = pairs[:-k], pairs[-k:]
    with open(TRAIN,"w") as f:
        for r in train: f.write(json.dumps(r)+"\n")
    with open(VAL,"w") as f:
        for r in val: f.write(json.dumps(r)+"\n")

    print(f"✅ wrote {len(train)} → {TRAIN}")
    print(f"✅ wrote {len(val)}   → {VAL}")

if __name__ == "__main__":
    main()