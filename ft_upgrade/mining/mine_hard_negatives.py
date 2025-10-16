import json, argparse
from openai import OpenAI
from dotenv import load_dotenv

def ask(client, model, messages):
    r = client.responses.create(model=model, input=messages)
    return r.output_text

def main(a):
    load_dotenv(); client = OpenAI()
    out = open(a.out,"w",encoding="utf-8")
    with open(a.infile,"r",encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            msgs = rec["messages"]
            base_ans = ask(client, a.base_model, msgs)
            ft_ans = ask(client, a.ft_model, msgs)
            chosen, rejected = (ft_ans, base_ans) if len(ft_ans)>=len(base_ans) else (base_ans, ft_ans)
            out.write(json.dumps({
                "prompt":{"messages":msgs},
                "chosen":{"role":"assistant","content":chosen},
                "rejected":{"role":"assistant","content":rejected}
            }, ensure_ascii=False)+"\n")
    out.close(); print("Wrote DPO pairs:", a.out)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--in", dest="infile", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--ft-model", required=True)
    main(ap.parse_args())
