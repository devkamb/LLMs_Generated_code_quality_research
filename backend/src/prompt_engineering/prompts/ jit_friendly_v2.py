from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="jit_friendly_v2",
    system="You write JAX that is jax.jit-friendly and pure (no side effects). Output code only.",
    user_template=(
        "Translate to JAX with these constraints:\n"
        "- Pure function (no mutation, prints, or side effects).\n"
        "- `import jax, import jax.numpy as jnp`.\n"
        "- Prefer functional style; avoid Python loops if trivially vectorizable.\n"
        "- No torch anywhere. Single fenced Python code block only.\n\n"
        "PyTorch:\n{source}\n"
    ),
)