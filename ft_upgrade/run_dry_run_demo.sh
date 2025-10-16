#!/usr/bin/env bash
set -euo pipefail
export FT_DRY_RUN=1
python3 ft_upgrade/sft/prepare_sft.py --in data/ --out data/curated/ || true
python3 ft_upgrade/mining/dedupe_jsonl.py --in data/curated/train_sft.jsonl --out data/curated/train_sft_dedup.jsonl || true
python3 ft_upgrade/sft/launch_sft.py --train data/curated/train_sft_dedup.jsonl --val data/curated/val_sft.jsonl --base gpt-4.1-mini
export FT_MODEL_ID="ft:dummy-model-id"
python3 ft_upgrade/sft/sample_infer.py