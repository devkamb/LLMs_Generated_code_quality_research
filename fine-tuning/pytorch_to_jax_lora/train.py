#!/usr/bin/env python3
"""
LoRA/QLoRA fine-tune script for PyTorch -> JAX translation on Llama-style models.
- Expects JSONL with fields: pytorch_code, jax_code (see auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl)
- Uses HF chat templates for prompting; outputs PEFT adapters.
"""

import argparse
import os
from typing import Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

SYSTEM_PROMPT = (
    "You are an expert ML systems engineer. Convert PyTorch code into idiomatic "
    "JAX/Flax while preserving tensor shapes, randomness seeds, dtypes, and semantics. "
    "Return only executable JAX/Flax code."
)


def build_messages(row: Dict, direction: str = "pytorch_to_jax") -> List[Dict[str, str]]:
    src = row.get("pytorch_code", "").strip()
    tgt = row.get("jax_code", "").strip()
    if not src:
        raise ValueError("pytorch_code missing/empty in an example")

    user_content = (
        f"Translate the following PyTorch program to {direction.replace('_', ' ')}. "
        "Match shapes, devices, RNG seeding, and return values. Do not add explanations.\n\n"
        f"PyTorch code:\n{src}\n\nJAX code:"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    if tgt:
        messages.append({"role": "assistant", "content": tgt})
    return messages


def tokenize_row(tokenizer, row, args):
    messages = build_messages(row, args.direction)
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=args.max_length,
        padding="max_length" if args.pad_to_max_length else False,
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized


def load_model_and_tokenizer(args):
    quant_cfg = None
    if args.use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        device_map="auto",
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
        quantization_config=quant_cfg,
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_cfg)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.print_trainable_parameters()
    return model, tokenizer


def get_datasets(tokenizer, args):
    dataset = load_dataset("json", data_files={"train": args.data_path})["train"]
    if args.max_train_samples:
        dataset = dataset.select(range(min(args.max_train_samples, len(dataset))))

    if args.val_split > 0:
        split = dataset.train_test_split(test_size=args.val_split, seed=42, shuffle=True)
        train_ds, val_ds = split["train"], split["test"]
    else:
        train_ds, val_ds = dataset, None

    def _tokenize(batch):
        return tokenize_row(tokenizer, batch, args)

    train_ds = train_ds.map(_tokenize, remove_columns=train_ds.column_names)
    if val_ds:
        val_ds = val_ds.map(_tokenize, remove_columns=val_ds.column_names)
    return train_ds, val_ds


def build_trainer(model, tokenizer, train_ds, val_ds, args):
    # Avoid mixed precision on CPU builds; only enable fp16/bf16 when CUDA is available.
    use_bf16 = args.bf16 and torch.cuda.is_available()
    use_fp16 = torch.cuda.is_available() and (not args.bf16)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.grad_accum_steps,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type=args.lr_scheduler,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if val_ds is not None else "no",
        eval_steps=args.eval_steps if val_ds is not None else None,
        bf16=use_bf16,
        fp16=use_fp16,
        gradient_checkpointing=args.gradient_checkpointing,
        dataloader_num_workers=4,
        report_to=[] if args.report_to_none else ["tensorboard"],
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    return trainer


def run_inference(tokenizer, model, args, max_examples: int = 3):
    ds = load_dataset("json", data_files={"train": args.data_path})["train"]
    for example in ds.select(range(min(max_examples, len(ds)))):
        messages = build_messages(example, args.direction)[:2]  # system + user
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            padding=True,
        ).to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("==== INPUT (PyTorch) ====")
        print(example.get("pytorch_code", ""))
        print("==== OUTPUT (JAX predicted) ====")
        print(text)
        print("==========================")


def parse_args():
    ap = argparse.ArgumentParser(description="LoRA fine-tune for PyTorch -> JAX translation")
    ap.add_argument("--data-path", default="auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl")
    ap.add_argument("--output-dir", default="./outputs/pytorch_to_jax_lora")
    ap.add_argument("--base-model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--adapter-path", default=None, help="Optional PEFT adapter to load for inference")
    ap.add_argument("--direction", default="pytorch_to_jax")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--num-epochs", type=float, default=2.0)
    ap.add_argument("--learning-rate", type=float, default=2e-4)
    ap.add_argument("--lr-scheduler", default="cosine")
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--per-device-train-batch-size", type=int, default=1)
    ap.add_argument("--per-device-eval-batch-size", type=int, default=1)
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-steps", type=int, default=200)
    ap.add_argument("--save-total-limit", type=int, default=3)
    ap.add_argument("--eval-steps", type=int, default=200)
    ap.add_argument("--val-split", type=float, default=0.02, help="Holdout ratio (0 disables eval)")
    ap.add_argument("--max-train-samples", type=int, default=None)
    ap.add_argument("--pad-to-max-length", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="Use bfloat16; recommended on A100/H100/H200")
    ap.add_argument("--use-4bit", action="store_true", help="Enable QLoRA 4-bit loading")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma separated module names to target with LoRA",
    )
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--report-to-none", action="store_true")
    ap.add_argument("--skip-train", action="store_true", help="Load adapter and just run sample inference")
    ap.add_argument("--do-sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.9)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.skip_train:
        quant_cfg = None
        if args.use_4bit:
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            device_map="auto",
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float16,
            quantization_config=quant_cfg,
        )
        if args.adapter_path:
            model = PeftModel.from_pretrained(model, args.adapter_path)
        model.eval()
        run_inference(tokenizer, model, args)
        return

    model, tokenizer = load_model_and_tokenizer(args)
    train_ds, val_ds = get_datasets(tokenizer, args)
    trainer = build_trainer(model, tokenizer, train_ds, val_ds, args)
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
