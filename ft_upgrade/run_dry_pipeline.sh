#!/usr/bin/env bash
set -euo pipefail
source .venv/bin/activate

mkdir -p fine-tuning/data/curated
cp fine-tuning/json/training_data_jax_vennela.json fine-tuning/data/curated/train_sft.jsonl 2>/dev/null || true

python3 ft_upgrade/mining/dedupe_jsonl.py \
  --in  fine-tuning/data/curated/train_sft.jsonl \
  --out fine-tuning/data/curated/train_sft_dedup.jsonl

FT_DRY_RUN=1 python3 ft_upgrade/sft/launch_sft.py \
  --train fine-tuning/data/curated/train_sft_dedup.jsonl \
  --val   fine-tuning/data/curated/val_sft.jsonl \
  --base gpt-4.1-mini

FT_DRY_RUN=1 FT_MODEL_ID="ft:dummy-model-id" python3 ft_upgrade/sft/sample_infer.py

FT_DRY_RUN=1 python3 ft_upgrade/eval/run_eval.py \
  --model ft:dummy-model-id \
  --eval fine-tuning/data/curated/train_sft.jsonl --dry-run