#!/bin/bash
#SBATCH --job-name=pt2jax-lora
#SBATCH --account=f2025.coms.4020c.01
#SBATCH --partition=instruction
#SBATCH --qos=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=pt2jax-%j.out
#SBATCH --comment="PyTorch->JAX LoRA"

module load cuda/12.1 2>/dev/null || true
module load pytorch-gpu/2.0.1-cu11.7-py3.9
source /tmp/kambala/pt2jax_env_gpu/bin/activate
export HF_HOME=${SCRATCH:-/tmp}/hf-cache
export TRANSFORMERS_CACHE=$HF_HOME
export HF_DATASETS_CACHE=$HF_HOME
export TOKENIZERS_PARALLELISM=false

cd /home/kambala/ondemand/data/sys/myjobs/projects/nova_jobs

python pytorch_to_jax_lora_qwen/train.py \
  --data-path /home/kambala/ondemand/data/sys/myjobs/projects/nova_jobs/data/kernelbench_pytorch_jax_pairs_inline.jsonl \
  --output-dir ./outputs/pytorch_to_jax_lora_qwen7b \
  --base-model Qwen/Qwen2.5-Coder-7B-Instruct \
  --num-epochs 0.5 \
  --per-device-train-batch-size 1 \
  --grad-accum-steps 8 \
  --val-split 0.02 \
  --save-steps 500 \
  --logging-steps 20 \
  --max-train-samples 200 \
  --max-length 2048
