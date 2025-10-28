from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="strict_translator_v2",
    system="You are a deterministic PyTorch→JAX translator. Output code only.",
    user_template=(
        "Translate to JAX with these hard MUST rules:\n"
        "1) Add at top: `import jax` and `import jax.numpy as jnp`.\n"
        "2) Keep the ORIGINAL function name and argument list exactly.\n"
        "3) No `torch` imports or calls anywhere.\n"
        "4) Use only `jnp` ops. Do not import numpy.\n"
        "5) Return ONLY one fenced Python block.\n\n"
        "PyTorch:\n{source}\n"
    ),
)