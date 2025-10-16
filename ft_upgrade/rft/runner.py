import subprocess, json, argparse, tempfile, os
def grade_answer(prompt:str, answer:str)->float:
    # Replace with your repo's grading script. For now, dummy reward: non-empty = 1.0
    return 1.0 if answer and len(answer.strip())>0 else 0.0

def main(a):
    out = open(a.out, "w", encoding="utf-8")
    for line in open(a.infile, "r", encoding="utf-8"):
        obj = json.loads(line)
        messages = obj["prompt"]["messages"]
        ans = obj["answer"]
        r = grade_answer(messages[-1]["content"], ans)
        obj["reward"] = r
        out.write(json.dumps(obj)+"\n")
    out.close(); print("Wrote rewards to", a.out)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
