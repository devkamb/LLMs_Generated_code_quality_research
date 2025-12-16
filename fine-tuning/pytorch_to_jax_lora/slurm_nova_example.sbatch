#!/bin/bash
#SBATCH --job-name=pt2jax-lora
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=24
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --partition=a100
#SBATCH --output=logs/pt2jax-%j.out
#SBATCH --comment="PyTorch->JAX LoRA"

# Adjust module/env setup for your cluster image
source ~/.bashrc
# Example: module load cuda/12.1 anaconda3
# conda activate your_env

# Cache dirs to keep downloads off home
export HF_HOME=${SCRATCH:-/tmp}/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME

# Set your HF token if the base model is gated
# export HF_TOKEN=...  # or use `huggingface-cli login`

cd /Users/prashanthkambalapally/Documents/prashanth_demo3/sd12_generated_code_quality_llm

srun torchrun --nproc_per_node=4 fine-tuning/pytorch_to_jax_lora/train.py \
  --data-path auto_eval/data/kernelbench_pytorch_jax_pairs_inline.jsonl \
  --output-dir outputs/pytorch_to_jax_lora \
  --base-model meta-llama/Meta-Llama-3-8B-Instruct \
  --use-4bit \
  --bf16 \
  --per-device-train-batch-size 1 \
  --grad-accum-steps 8 \
  --num-epochs 2 \
  --val-split 0.02 \
  --save-steps 500 \
  --logging-steps 20 \
  --gradient-checkpointing
