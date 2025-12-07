# Prompt families for experiments

- Structured (analyze → plan → code → self-check).
- Test-first (enumerate behaviors/tests, then code).
- Self-review/refactor (second pass critique and fix).
- Signature locking (preserve provided interfaces and invariants).
- Performance-aware (highlight vectorization/memory patterns).

Parameters to vary:
- Temperature/top_p, max tokens.
- System reminders: "no hallucinated APIs", "keep semantics with provided reference".
- Context inclusion: embed reference code snippets from raw data (read-only) for comparison.
