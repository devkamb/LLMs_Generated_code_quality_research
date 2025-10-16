# ft_upgrade/sft/launch_sft.py
import os, time, argparse, yaml

FT_DRY = os.getenv("FT_DRY_RUN") == "1"

if not FT_DRY:
    from dotenv import load_dotenv
    from openai import OpenAI

def _make_client():
    if FT_DRY:
        class FileObj:
            def __init__(self, _id): self.id = _id
        class DummyJobs:
            @staticmethod
            def create(**kw):
                print("[DRY-RUN] fine_tuning.jobs.create called with:")
                for k,v in kw.items():
                    if k in ("training_file","validation_file"): continue
                    print(f"  - {k}: {v}")
                return type("Job", (), {"id":"ftjob_dummy","status":"running"})
            @staticmethod
            def retrieve(_id):
                return type("Job", (), {"status":"succeeded","fine_tuned_model":"ft:dummy-model-id"})
        class DummyFT: jobs = DummyJobs
        class DummyFiles:
            @staticmethod
            def create(file=None, purpose=None):
                print(f"[DRY-RUN] files.create(file={getattr(file,'name',file)}, purpose={purpose})")
                return FileObj(_id="file_dummy")
        class DummyClient:
            files = DummyFiles()
            fine_tuning = DummyFT()
        return DummyClient()
    else:
        load_dotenv()
        return OpenAI()

def main(a):
    client = _make_client()
    cfg = yaml.safe_load(open(a.config, "r")) if os.path.exists(a.config) else {}
    model = a.base or cfg.get("base_model","gpt-4.1-mini")
    epochs = a.epochs or cfg.get("epochs",3)
    batch_size = cfg.get("batch_size","auto")
    lr_mult = cfg.get("lr_mult",1.0)
    project_name = cfg.get("project_name","code-assistant")

    train = client.files.create(file=open(a.train,"rb"), purpose="fine-tune")
    val   = client.files.create(file=open(a.val,"rb"),   purpose="fine-tune")

    job = client.fine_tuning.jobs.create(
        model=model,
        training_file=train.id,
        validation_file=val.id,
        hyperparameters={
            "n_epochs": epochs,
            "batch_size": batch_size,
            "learning_rate_multiplier": lr_mult
        },
        suffix=f"{project_name}-sft"
    )
    print("job:", job.id, "status:", job.status)

    while True:
        j = client.fine_tuning.jobs.retrieve(job.id)
        print(j.status)
        if j.status in ("succeeded","failed","cancelled"):
            break
        if FT_DRY:
            break
        time.sleep(10)

    if getattr(j, "status", None) == "succeeded":
        print("Fine-tuned model:", getattr(j, "fine_tuned_model", "ft:unknown"))

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--base")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--config", default="ft_upgrade/config.yaml")
    main(ap.parse_args())