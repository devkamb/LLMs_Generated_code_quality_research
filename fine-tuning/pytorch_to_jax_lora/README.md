## PyTorch -> JAX LoRA fine-tune (Llama)

This folder contains a self-contained recipe to fine-tune an instruction Llama model to translate PyTorch code to JAX/Flax. It uses the inline kernelbench pairs already in the repo and targets Nova A100/H200 nodes, but also runs on any single GPU.

### 0) Dependencies

- Python 3.10+ recommended
- Packages: `transformers>=4.40.0`, `peft>=0.11.0`, `datasets`, `accelerate`, `bitsandbytes` (for QLoRA), `torch` (CUDA build), `sentencepiece`, `protobuf<5`
- Install example (inside your env):
  ```bash
  pip install -U "transformers>=4.40.0" "peft>=0.11.0" datasets accelerate bitsandbytes "torch>=2.2.0" sentencepiece "protobuf<5"
  ```

### 1) Data

We reuse the generated pairs in `auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl`. Each line has `pytorch_code` and `jax_code`.

Optional: you can append more pairs in the same JSONL schema or point `--data-path` to another file.

### 2) Single-GPU quickstart

```bash
cd sd12_generated_code_quality_llm
python fine-tuning/pytorch_to_jax_lora/train.py \
  --data-path auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl \
  --output-dir ./outputs/pytorch_to_jax_lora \
  --base-model meta-llama/Meta-Llama-3-8B-Instruct \
  --use-4bit \
  --num-epochs 2
```

Outputs: adapter weights land in `output-dir` (PEFT format) plus Trainer logs/checkpoints.

### 3) Multi-GPU on Nova (Slurm)

Submit the provided example (edit env/module bits to match your setup):
```bash
sbatch fine-tuning/pytorch_to_jax_lora/slurm_nova_example.sbatch
```

Key tunables in the script:
- `--nproc_per_node` (GPUs per node)
- `--per-device-train-batch-size`, `--grad-accum-steps` to hit desired global batch
- `--use-4bit` keeps memory low; drop it for full BF16 training on H100/H200/A100

### 4) Inference with the trained adapter

```bash
python fine-tuning/pytorch_to_jax_lora/train.py \
  --data-path auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl \
  --output-dir ./outputs/pytorch_to_jax_lora \
  --base-model meta-llama/Meta-Llama-3-8B-Instruct \
  --use-4bit \
  --skip-train \
  --adapter-path ./outputs/pytorch_to_jax_lora/checkpoint-XXXX
```
This will just load the base model + adapter and run a few sample generations printed to stdout (no training).

### 5) Tips for universal migration use-cases

- Add more directions by prefixing the prompt (e.g., `Translate PyTorch -> TensorFlow` or `Python -> Java`). Keep the same JSONL schema but add a `direction` field and make the prompt construction conditional.
- Balance datasets per direction to avoid overfitting to PyTorch -> JAX.
- For higher quality: increase steps/epochs, raise max context (e.g., 8k), and add human-ranked pairs; then run a small DPO/ORPO stage.
