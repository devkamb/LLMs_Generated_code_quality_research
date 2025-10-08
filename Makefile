# Makefile — quick commands for Demo 2
PY=python
SNIPPET?=examples/snippets/pt_linear_relu.py
NAME?=$(notdir $(SNIPPET:.py=))
BEST_PROMPT=backend/prompts/best_prompt.yaml

.PHONY: live report prod clean cache snippet
# === Help Section ==================================================
# Run "make help" to see this list

help:
	@echo "\033[1;36m🧠  Available commands for Prompt Engineering Demo 2\033[0m"
	@echo "\033[0;33mmake live\033[0m      - Run multi-prompt evaluation (live API, saves CSV + cache)"
	@echo "\033[0;33mmake report\033[0m    - Summarize scores & export best_prompt.yaml"
	@echo "\033[0;33mmake prod\033[0m      - Run final model using best prompt (cheap cached mode)"
	@echo "\033[0;33mmake cache\033[0m     - Clear local cache.json (forces fresh API calls)"
	@echo ""
	@echo "💡 Example: make live SNIPPET=examples/snippets/pt_simplenet.py"



# 1) run multi-prompt evaluation (live API) and write CSV+cache
live:
	$(PY) backend/src/prompt_run.py --mode live --snippet $(SNIPPET) --name $(NAME)

# 2) read CSV, rank prompts, export best_prompt.yaml
report:
	$(PY) backend/src/prompt_report.py

# 3) cheap production run using best_prompt.yaml (uses cache automatically)
prod:
	$(PY) backend/src/prompt_run.py --mode live --template $(BEST_PROMPT) --snippet $(SNIPPET) --name $(NAME)

# 4) clear cache if you want to force a fresh API call
cache:
	rm -f backend/results/cache.json


# 5) quick helper: create a new snippet file from stdin or a template
snippet:
	@mkdir -p examples/snippets
	@if [ -z "$(FILE)" ]; then echo "Usage: make snippet FILE=examples/snippets/my_snippet.py"; exit 1; fi
	@touch $(FILE); echo "# paste your PyTorch code here" > $(FILE)
	@echo "Created $(FILE)"

serve:
	python -m uvicorn backend.src.server:app --reload --port 8000

front:
	cd frontend && npm run dev

