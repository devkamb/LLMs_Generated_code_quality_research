# Code Quality Metrics (prompt experiments)

- Static correctness/health:
  - Lint/format (ruff/flake8, black/isort parity) — count errors.
  - Type check (mypy/pyright where stubs/types exist).
  - Complexity (cyclomatic) and size (SLOC) to detect bloat.
- Behavioral:
  - Unit tests (task-specific); track pass/fail and coverage when available.
  - Equivalence checks vs. reference outputs (for paired kernels).
- Safety/clarity:
  - Docstring presence on public functions.
  - Forbidden patterns (catch-all except, eval/exec, global state).
  - API correctness heuristics (e.g., torch/jax misuse detectors).
- Scoring suggestion:
  - Start with weighted sum: tests (60), lint/type (20), complexity/size (10), docs/safety (10).
  - Keep raw sub-metrics per task for comparison across prompts.
