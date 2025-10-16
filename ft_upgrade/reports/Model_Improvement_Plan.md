# Model Improvement & Fine-Tuning Worklog
Date: 2025-10-16

## What changed (without modifying original code)
- Added `ft_upgrade/` overlay with data prep, dedupe, mining, eval, and launch scripts.
- Scripts are ready to fine-tune on OpenAI when access returns.
- Evaluation harness created to compare base vs FT model.

## Evidence of work
- Directory + scripts created automatically from this session.
- Use the commands in README to produce datasets, launch FT, and print metrics.
- Keep this file updated with run IDs, metrics, and examples.

## Next steps
- Prepare clean SFT dataset from project logs.
- When access is restored, run SFT (3 epochs), then evaluate and paste metrics below.

## Metrics (fill once you run)
- Base EM/RM: ___ / ___
- FT EM/RM: ___ / ___
