# sd12_generated_code_quality_llm

Benchmarking and evaluating LLM-generated translations of PyTorch kernel-style code across multiple ML frameworks (JAX, TensorFlow, scikit-learn) with structural, functional, and code quality metrics.

## 1. Objective

Automate:

- Translation of reference PyTorch snippets to other frameworks.
- Execution-based correctness validation vs canonical PyTorch outputs.
- Collection of runtime, memory, and compute utilization deltas.
- Structural + maintainability metrics (complexity, duplication, similarity).
- Aggregation + export to Google Cloud Storage (GCS) for downstream analysis.

## 2. Key Features

- Multi-model evaluation (see MODEL_REGISTRY).
- Reasoning level prompting (minimal | low | medium | high).
- Deterministic test suites per framework.
- Error categorization (syntax vs runtime).
- Metrics-rich CSV output (code + performance + quality dimensions).
- Pluggable test factories via sample*tests*\* modules.
- Levenshtein-based similarity + Radon code analysis.

## 3. High-Level Architecture

1. Data loading: KernelBench (level_1 split) via Hugging Face parquet.
2. Baseline execution: PyTorch snippet executed for each test input.
3. Translation: LLM produces target framework code implementing class Model with forward().
4. Target execution: Code dynamically imported, executed, compared numerically to baseline.
5. Metrics computation: Structural + resource deltas.
6. Aggregation: Row appended to in-memory results list.
7. Export: Flush to temp CSV and upload to GCS bucket.

```
research/
  src/core/
    run_models.py        # Orchestrator + metrics + execution
    ai_models.py         # MODEL_REGISTRY + get_model (not shown here)
  sample_tests/
    sample_tests_pytorch.py
    sample_tests_jax.py
    sample_tests_tensorflow.py
    sample_tests_sklearn.py
docs/
  (add design / metrics specs as needed)
```

## 4. Data Source

- KernelBench (ScalingIntelligence/KernelBench) level_1:
  hf://datasets/ScalingIntelligence/KernelBench/data/level_1-00000-of-00001.parquet
- Sorted by problem_id for reproducibility.
- Currently slice is restricted (code samples list is empty in provided snippet; adjust slice in run_model).

## 5. Runtime Flow (run_all_models → run_model)

```
for model in MODEL_REGISTRY:
  select reasoning levels
  run_model(model, dataframe, reasoning_level):
    iterate code samples
      classify sample -> input arity pattern
      run baseline (PyTorch) tests
      for each target framework != PyTorch:
        generate translated code
        compute code metrics
        run tests
        compare outputs (shape + allclose)
        categorize errors
        compute performance deltas
        append result row
write + upload CSV
```

## 6. Metrics Captured (per (model, reasoning, framework, sample))

| Field                   | Description                                      |
| ----------------------- | ------------------------------------------------ |
| id                      | Sequential row id                                |
| model_name              | Registry key                                     |
| reasoning_level         | Prompt reasoning depth                           |
| ml_framework            | Target framework (non-PyTorch)                   |
| sample_num              | Kernel/problem id                                |
| test_results            | JSON {PASS: int, FAIL: {category: count}}        |
| original_loc            | Baseline LOC                                     |
| loc_difference          | Generated LOC - baseline LOC                     |
| num_forward_inputs      | Expected forward() args (# of matrices / params) |
| levenshtein_similarity  | Normalized similarity to baseline                |
| avg_runtime             | (gen_avg_time - baseline_avg_time) seconds       |
| avg_memory_usage        | (gen_avg_peak - baseline_avg_peak) MB            |
| avg_compute_utilization | CPU delta (%)                                    |
| cyclomatic_complexity   | Mean complexity from Radon                       |
| readability_score       | Radon MI (first element)                         |
| duplication_redundancy  | 1 - unique_line_count / total_lines              |

Error categories (categorize_error):

- Compilation Error (SyntaxError / IndentationError)
- Runtime Error: TypeError
- Runtime Error: ValueError
- Runtime Error: IndexError
- Runtime Error: AttributeError
- Runtime Error: Other <raw message>

Comparison rules:

- Shape equality
- Numerical equality: jnp.allclose(atol=1e-6)

## 7. Installation

### Prerequisites

- Python 3.10+
- Valid GCP credentials (if uploading)
- Sufficient isolation (dynamic code execution is not sandboxed)

### Suggested Setup

```
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # create this file (see dependencies list)
```

### Core Python Dependencies (inferred)

```
pandas
jax
torch
tensorflow
scikit-learn
radon
psutil
google-cloud-storage
```

Optional:

```
pyarrow
```

## 8. Environment Variables

```
GOOGLE_APPLICATION_CREDENTIALS=/path/to/service_account.json
GCS_BUCKET=model_sample_reasoning_framework_runs  # if parameterizing
```

## 9. Running

Minimal:

```
python research/src/core/run_models.py
```

Common adjustments inside run_models.py:

- Expand code_samples slice (currently df.iloc[:0,...]) to real range.
- Parameterize reasoning_levels.
- Toggle GCS upload block.

## 10. Adding a New Model

1. Edit research/src/core/ai_models.py:
   - Implement class with generate(prompt, reasoning_level=...) -> str
   - Register in MODEL_REGISTRY.
2. Confirm model key appears in run_all_models iteration.
3. (Optional) Adjust reasoning_levels logic.

## 11. Adding a New Framework

1. Add new Framework enum member.
2. Provide sample*tests*<framework>.py with:
   - get*standard*<framework>_tests_<pattern>()
3. Map in FRAMEWORK_FUNCTIONS.
4. Ensure translation prompt supports target framework semantics.

## 12. Adding / Modifying Test Patterns

Patterns inferred:

- 1_matrix
- 2_matrices
- 3_matrices
- matrix_with_float

Each factory returns:

```
[
  {"inputs": [arg1, arg2, ...]},
  ...
]
```

Baseline PyTorch factories must align index-wise with target framework factories.

## 13. CSV Export

- Temporary file created via tempfile.
- Uploaded to bucket: model_sample_reasoning_framework_runs (hardcoded).
- Name: results.csv (consider parameterizing).
- Delete temp file after upload.

## 14. Performance Measurement Notes

- Memory: tracemalloc peak (Python allocations only, not GPU).
- CPU utilization: psutil.cpu_percent snapshot delta (coarse, not per-thread).
- Timing: wall clock (time.time()).
- Improvements show as negative deltas.

## 15. Code Quality Measurement

- Cyclomatic complexity: average over code objects.
- Readability: first MI score (Radon multi output).
- Duplication: line-level redundancy ratio.
- Similarity: difflib.SequenceMatcher ratio.

## 16. Security Considerations

- Dynamic import executes arbitrary model-generated code.
- Run inside isolated container / non-privileged context.
- No network egress restriction currently enforced.

## 17. Troubleshooting

| Issue                              | Cause                          | Action                                              |
| ---------------------------------- | ------------------------------ | --------------------------------------------------- |
| Empty results.csv                  | code_samples slice zero-length | Adjust df.iloc slice                                |
| All tests FAIL (Compilation Error) | Model emitted wrapper text     | Strengthen prompt / post-filter                     |
| Radon exceptions                   | Malformed code                 | Catch already handled; review generated snippet     |
| GCS upload fail                    | Credentials / bucket missing   | Verify GOOGLE_APPLICATION_CREDENTIALS & bucket name |
| Negative CPU utilization           | Sampling artifact              | Treat as noise; optionally smooth                   |

## 18. Roadmap (Suggested)

- Parameterize dataset split & sample count.
- GPU metrics (if using torch / tf with GPU).
- Sandbox (subprocess + timeouts).
- Retry strategy for transient model output errors.
- HTML / parquet result export.
- Statistical similarity beyond allclose (distributional tests).

## 19. Contributing

1. Fork / branch
2. Add or modify tests
3. Run full evaluation on a reduced subset before PR
4. Submit MR with:
   - Rationale
   - Sample diff of metrics impact
   - Added dependencies justification

## 20. Testing

Add lightweight unit tests (suggested, not yet present):

- Deterministic metrics for known small snippet
- compare_outputs edge cases
- categorize_error mapping
- compute_metrics robustness on malformed code

## 21. FAQ

Q: Why compare everything to PyTorch?
A: Serves as canonical baseline; translation direction is one-to-many.

Q: Why not reuse ONNX / converters?
A: Focus is on LLM translation evaluation quality, not production conversion.

Q: Why not store raw generated code?
A: Can be added; currently only derived metrics saved to keep CSV compact.

## 22. License

Add LICENSE file (MIT / Apache-2.0 recommended).

## 23. Acknowledgments

- KernelBench dataset authors
- Radon project
- Hugging Face datasets infra

## 24. Quick Start (Minimal Example)

```
# Expand slice in run_model (temporarily):
code_samples = df.iloc[:3, 0].tolist()
problem_ids = df.iloc[:3]['problem_id'].tolist()

python research/src/core/run_models.py
# Inspect printed metrics + uploaded CSV
```

## 25. Disclaimer

Some sections inferred from available code; update as repository evolves.

---

## 26. Auth API (Added)

Basic user authentication (FastAPI backend):

Endpoints:

1. `POST /api/v1/users/register` JSON `{email, password, full_name?}` -> 200 creates user.
2. `POST /api/v1/auth/login` Form data (`username`, `password`) -> JWT `{access_token, token_type}`.
3. `GET /api/v1/users/me` Header `Authorization: Bearer <token>` -> authenticated user profile.

Password hashing uses `pbkdf2_sha256` (portable, no bcrypt 72-byte limit). Token expiry configurable via `access_token_expire_minutes` in `.env`.

Environment variables (excerpt):

```env
SECRET_KEY=your-secret
ALGORITHM=HS256
ACCESS_TOKEN_EXPIRE_MINUTES=30
```

In code they are accessed as `secret_key`, `algorithm`, `access_token_expire_minutes` (snake_case).

Minimal test (see `backend/tests/test_auth_flow.py`) covers register → login → me.

---
