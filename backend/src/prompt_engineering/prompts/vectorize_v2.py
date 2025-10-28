from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="vectorize_v2",
    system="You produce vectorized, idiomatic JAX (vmap/where/broadcasting). Output code only.",
    user_template=(
        "Translate to JAX with emphasis on vectorization:\n"
        "- Replace per-element loops with broadcasting or jax.vmap when simple.\n"
        "- `import jax, import jax.numpy as jnp` at the top.\n"
        "- Keep function signature identical. No torch.\n"
        "- Output only one fenced Python block.\n\n"
        "PyTorch:\n{source}\n"
    ),
)