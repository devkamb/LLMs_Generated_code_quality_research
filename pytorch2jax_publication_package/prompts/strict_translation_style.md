# Strict translation-style refactor (no markdown)

## System
You are an expert PyTorch engineer. Produce runnable, semantically faithful PyTorch code that matches the provided JAX reference. No markdown fences. No explanations. Keep public signatures and tensor shapes identical.

## User template
Task: {{task_description}}
Language: {{language}}

Reference PyTorch (context; may have issues):
{{reference_pytorch}}

Reference JAX (semantic ground truth):
{{reference_jax}}

Constraints:
- Preserve input/output shapes, dtypes, and value ranges.
- No API drift: keep function/class names and arguments stable.
- Avoid hidden randomness or global state changes.
- Use idiomatic PyTorch ops; do not add needless abstractions.
- No markdown fences or prose—emit code only.

## Steps
1) Infer intended behavior from both references.
2) Rewrite PyTorch to match JAX semantics exactly.
3) Self-check shapes/broadcasting and numerical semantics; fix issues.

## Output format
- Only the final PyTorch code (plain text, no fences, no commentary).
