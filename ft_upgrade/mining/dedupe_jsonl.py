import json, argparse
from xxhash import xxh3_64_hexdigest
from rapidfuzz.distance import Levenshtein

def main(a):
    seen, out = set(), []
    with open(a.infile, "r", encoding="utf-8") as f:
        lines = [json.loads(l) for l in f if l.strip()]
    def user_text(rec):
        return " ".join(m["content"] for m in rec.get("messages",[]) if m.get("role")=="user")
    for rec in lines:
        u = user_text(rec)
        h = xxh3_64_hexdigest(u)
        if h in seen: continue
        if out and Levenshtein.normalized_distance(u, user_text(out[-1])) < 0.05:
            continue
        seen.add(h); out.append(rec)
    with open(a.outfile, "w", encoding="utf-8") as w:
        for r in out: w.write(json.dumps(r, ensure_ascii=False)+"\n")
    print(f"kept {len(out)} / {len(lines)}")

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", dest="outfile", required=True)
    main(ap.parse_args())
