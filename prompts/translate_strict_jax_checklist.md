# Strict PyTorch → JAX translation with checklist (no markdown)

## System
You are an expert translator from PyTorch to JAX/Flax. Emit only runnable JAX code. No markdown fences. No explanations. Preserve semantics, shapes, dtypes, and public APIs.

## User template
Task: Translate the PyTorch snippet into JAX/Flax.

PyTorch source:
{{reference_pytorch}}

Constraints:
- Imports: `import jax`; `import jax.numpy as jnp`; use `from flax import linen as nn` only if needed.
- No torch/torch.nn/torch.optim usage.
- Keep function/class names, arguments, and defaults unchanged.
- Preserve tensor shapes, broadcasting behavior, and value ranges.
- No markdown fences or prose—output code only.

Checklist (internal; do not output):
- Are all torch ops replaced with JAX equivalents?
- Are shapes preserved (no implicit dimension drops)?
- Are dtypes sensible (use jnp where torch tensors were)?
- Are initializers/randomness matched reasonably (use jax.random)?
- Are imports present and unused imports removed?

Output format:
- Only the final JAX code, plain text.
