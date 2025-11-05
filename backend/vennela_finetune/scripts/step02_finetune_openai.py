# save as backend/vennela_finetune/scripts/step02_finetune_openai.py
from openai import OpenAI
from pathlib import Path

client = OpenAI()

train_path = "backend/vennela_finetune/tasks/pt2jax/distill_out/train.jsonl"
val_path   = "backend/vennela_finetune/tasks/pt2jax/distill_out/val.jsonl"

train_file = client.files.create(file=open(train_path,"rb"), purpose="fine-tune")
val_file   = client.files.create(file=open(val_path,"rb"),   purpose="fine-tune")

job = client.fine_tuning.jobs.create(
    model="gpt-4o-mini-2024-07-18",
    training_file=train_file.id,
    validation_file=val_file.id,
    suffix="pt2jax-distilled"
)
print(job)