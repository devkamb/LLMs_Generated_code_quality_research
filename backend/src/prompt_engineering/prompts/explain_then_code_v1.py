from dataclasses import dataclass

@dataclass
class Prompt:
    name: str
    system: str
    user_template: str

PROMPT = Prompt(
    name="explain_then_code_v1",
    system="You are a senior ML engineer who first thinks, then outputs only final code.",
    user_template=(
        "Task: Convert PyTorch to JAX.\n"
        "Before generating, think internally about tensor ops equivalence, then output only final code.\n"
        "Use jnp operations and ensure the code is runnable with JAX.\n"
        "Output only one fenced Python code block.\n\n"
        "PyTorch code:\n{source}\n"
    ),
)