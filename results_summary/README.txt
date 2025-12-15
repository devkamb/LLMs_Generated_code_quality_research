results_summary/
├─ prompt_runs/        # prompt-engineering experiment logs/reports
│   (copied from prompt_experiments/logs/*)
├─ finetune_runs/      # OpenAI FT runs for CodeLlama FT model
│   run_ft_gpt4omini_full.jsonl          # full 212-task run
│   run_ft_gpt4omini_test.jsonl          # small smoke test
│   run_ft_gpt4omini_no_runtime_test.jsonl# test with SCORE_MODE=no_runtime
