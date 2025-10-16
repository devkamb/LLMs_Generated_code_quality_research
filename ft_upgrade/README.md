# ft_upgrade (overlay)
**Purpose:** Improve fine-tuning quality *without modifying* the original project. This folder is self-contained.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r ft_upgrade/requirements.txt
cp ft_upgrade/.env.example .env  # then paste your OPENAI_API_KEY

# Prepare SFT data from existing logs in ./data or project files
python ft_upgrade/sft/prepare_sft.py --in "/mnt/data/project_zip_extract/data" --out "/mnt/data/project_zip_extract/data/curated"

# Dedupe/clean
python ft_upgrade/mining/dedupe_jsonl.py --in "/mnt/data/project_zip_extract/data/curated/train_sft.jsonl" --out "/mnt/data/project_zip_extract/data/curated/train_sft_dedup.jsonl"

# Launch SFT (after you regain OpenAI access)
python ft_upgrade/sft/launch_sft.py --train "/mnt/data/project_zip_extract/data/curated/train_sft_dedup.jsonl" --val "/mnt/data/project_zip_extract/data/curated/val_sft.jsonl" --base gpt-4.1-mini

# Evaluate
python ft_upgrade/eval/run_eval.py --model ft:YOUR_MODEL_ID --eval "/mnt/data/project_zip_extract/data/eval/heldout.jsonl"
```
## Notes
- Keeps original code intact. All improvements live here.
- If your raw logs aren't in `./data`, point `--in` to wherever they are in the project.
