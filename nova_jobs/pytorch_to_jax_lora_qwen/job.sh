#!/bin/bash
#SBATCH --job-name=pt2jax-lora
#SBATCH --partition=nova           # default Nova queue; change only if you know a different valid one
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=pt2jax-%j.out
#SBATCH --comment="PyTorch->JAX LoRA (Qwen2.5 Coder 7B)"
# SBATCH --account=research-staff   # set to your actual account if required
# SBATCH --qos=normal               # set to a valid QoS for your account, or remove if not required

module load cuda/12.1 2>/dev/null || true
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate pt2jax

export HF_HOME=${SCRATCH:-/tmp}/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME

cd /home/kambala/ondemand/data/sys/myjobs/projects/nova_jobs/pytorch_to_jax_lora_qwen

python train.py \
  --data-path /home/kambala/ondemand/data/sys/myjobs/projects/nova_jobs/data/kernelbench_pytorch_jax_pairs_inline.jsonl \
  --output-dir ./outputs/pytorch_to_jax_lora_qwen7b \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --use-4bit \
  --bf16 \
  --num-epochs 1 \
  --per-device-train-batch-size 1 \
  --grad-accum-steps 8 \
  --val-split 0.02 \
  --save-steps 500 \
  --logging-steps 20 \
  --max-train-samples 200
