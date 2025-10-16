import json, argparse, os
"""
Turn two run directories (base vs ft outputs) into DPO pairs.
Each input JSONL line should be: {"messages":[...], "base":"...", "ft":"..."}
We label the better one as 'chosen' via a simple heuristic (length as default).
"""
def main(a):
    out = open(a.out, "w", encoding="utf-8")
    with open(a.infile,"r",encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            ex = json.loads(line)
            msgs = ex["messages"]
            base = ex.get("base","")
            ft = ex.get("ft","")
            chosen, rejected = (ft, base) if len(ft)>=len(base) else (base, ft)
            out.write(json.dumps({
                "prompt":{"messages":msgs},
                "chosen":{"role":"assistant","content":chosen},
                "rejected":{"role":"assistant","content":rejected}
            }, ensure_ascii=False)+"\n")
    out.close(); print("Wrote", a.out)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
