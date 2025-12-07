# src/translator_gpt41_strict.py

import os
from typing import Optional, Iterable, List

from openai import OpenAI


def _extract_code_block(text: str) -> str:
    """
    Return plain code from a chat response with or without ``` fences.
    We still support fenced output just in case the model ignores instructions.
    """
    t = text.strip()
    if "```" not in t:
        return t
    parts = t.split("```")
    blocks = [p for p in parts if p.strip()]
    code = max(blocks, key=len)
    lines = code.splitlines()
    # Drop a leading language tag if present
    if lines and lines[0].strip().lower().startswith(("python", "py")):
        lines = lines[1:]
    return "\n".join(lines).strip()


def strict_translate(
    pytorch_src: str,
    client: Optional[OpenAI] = None,
    model: Optional[str] = None,
    temperature: float = 0.0,
) -> str:
    """
    Translate a single PyTorch snippet into JAX/Flax using a strict prompt
    aimed at maximizing runtime success + structural quality.
    """
    if client is None:
        client = OpenAI()

    if model is None:
        model = os.getenv("TRANSLATE_MODEL", "gpt-4.1")

    system = (
        "You are an expert in PyTorch-to-JAX/Flax code translation. "
        "Your goal is to produce JAX/Flax code that RUNS without errors, "
        "preserves tensor logic and shapes, and looks like code a human "
        "would actually maintain."
    )

    user = f"""
You will be given a single PyTorch code snippet.

Convert it into **runnable JAX/Flax code** with these constraints:

1. Goal:
   - The code must run without syntax errors or missing imports.
   - Preserve the original tensor logic and shapes as closely as possible.

2. Imports:
   - Use:
       import jax
       import jax.numpy as jnp
   - For neural networks, use:
       from flax import linen as nn
     ONLY if they are actually needed.

3. No PyTorch:
   - Remove all torch / torch.nn / torch.optim imports and usage.
   - Replace PyTorch tensors & ops with JAX equivalents (jnp and JAX APIs).

4. Devices:
   - Target CPU or generic JAX; do not assume GPUs.
   - Do not use .cuda() or other device-specific code.

5. Style:
   - Prefer pure functions or small nn.Module-like classes (Flax nn.Module).
   - Keep naming and structure reasonably close to the original so that
     a reviewer can easily align PyTorch and JAX versions.

6. Output format:
   - Return ONLY a single, self-contained JAX/Flax Python module.
   - No markdown.
   - No ``` fences.
   - No extra commentary or explanation.

[PyTorch snippet]
{pytorch_src}
""".strip()

    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )

    text = resp.choices[0].message.content or ""
    text = _extract_code_block(text)
    return text.strip()


def batch_translate_dir(
    in_dir: str,
    out_dir: str,
    model_env: str = "TRANSLATE_MODEL",
    temperature: float = 0.0,
    progress_files: bool = True,
    max_files: Optional[int] = None,
) -> List[str]:
    """
    Translate all .py files in `in_dir` to JAX/Flax and write them to `out_dir`.

    This is the function that collect_results.py expects. It supports:
      - temperature=...
      - progress_files=True/False   (show tqdm)
      - max_files=N                 (optional truncate)
    """
    from tqdm import tqdm

    os.makedirs(out_dir, exist_ok=True)

    model = os.getenv(model_env, "gpt-4.1")
    client = OpenAI()

    files = sorted(
        f for f in os.listdir(in_dir)
        if f.endswith(".py")
    )
    if max_files is not None:
        files = files[:max_files]

    iterator: Iterable[str]
    if progress_files:
        iterator = tqdm(files, desc="Translating to JAX (strict)")
    else:
        iterator = files

    written: List[str] = []
    for fname in iterator:
        src_path = os.path.join(in_dir, fname)
        with open(src_path, "r", encoding="utf-8") as f:
            pytorch_src = f.read()

        jax_code = strict_translate(
            pytorch_src,
            client=client,
            model=model,
            temperature=temperature,
        )

        out_name = fname.replace(".py", "_jax.py")
        out_path = os.path.join(out_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as wf:
            wf.write(jax_code)

        written.append(out_path)

    return written


if __name__ == "__main__":
    # Simple manual test: read PyTorch code from stdin, print JAX.
    import sys

    src = sys.stdin.read()
    out = strict_translate(src)
    print(out)