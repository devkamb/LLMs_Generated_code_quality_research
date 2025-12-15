#!/bin/bash
#SBATCH -p nova
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -J codelama_eval
#SBATCH -o codelama_eval.out

module load python
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch transformers peft bitsandbytes

cd /home/vennela5/sd12_generated_code_quality_llm
python -m backend.src.scripts.experiment_runner \
  --prompt prompts/translate_strict_jax_checklist.md \
  --tasks prompt_experiments/results/kernelbench_tasks.jsonl \
  --model local-hf \
  --hf_model_path /home/vennela5/CodeLlama-7b-Instruct-hf \
  --hf_base_model /home/vennela5/base_CodeLlama-7b-Instruct-hf \
  --hf_load_bits 8 \
  --seed 0 \
  --output /home/vennela5/run_codelama_ft.jsonl \
  --limit 212
