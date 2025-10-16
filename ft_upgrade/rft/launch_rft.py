import argparse, time
from openai import OpenAI
from dotenv import load_dotenv

def main(a):
    load_dotenv(); client = OpenAI()
    train = client.files.create(file=open(a.train,"rb"), purpose="fine-tune")
    test  = client.files.create(file=open(a.test,"rb"),  purpose="fine-tune")
    job = client.fine_tuning.jobs.create(
        model=a.base,
        training_file=train.id,
        test_file=test.id,
        method="rft",
        suffix="code-assistant-rft"
    )
    print("job:", job.id)
    while True:
        j = client.fine_tuning.jobs.retrieve(job.id)
        print(j.status)
        if j.status in ("succeeded","failed","cancelled"): break
        time.sleep(10)
    if j.status=="succeeded":
        print("Fine-tuned model:", j.fine_tuned_model)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--base", required=True)
    main(ap.parse_args())
