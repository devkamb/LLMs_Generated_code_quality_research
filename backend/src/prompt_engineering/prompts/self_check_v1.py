from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="self_check_v1",
    system=("You first check a hidden checklist then output only final code. "
            "Never print your reasoning."),
    user_template=(
        "Task: PyTorch→JAX. Hidden checklist (do not print):\n"
        "✓ imports are exactly `import jax` and `import jax.numpy as jnp`\n"
        "✓ function name and args match the original\n"
        "✓ torch removed, no numpy used\n"
        "✓ shapes preserved, jnp ops used\n"
        "Output ONLY the final code as one fenced Python block.\n\n"
        "PyTorch:\n{source}\n"
    ),
)