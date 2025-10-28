from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="minimal_patch_v2",
    system="You produce minimal-diff JAX rewrites (keep structure nearly identical).",
    user_template=(
        "Convert to JAX using the SMALLEST textual diff:\n"
        "- Preserve control flow and variable names.\n"
        "- Replace torch ops with jnp equivalents, keep shapes.\n"
        "- Include only `import jax, import jax.numpy as jnp`.\n"
        "- Output one fenced Python block, nothing else.\n\n"
        "PyTorch:\n{source}\n"
    ),
)