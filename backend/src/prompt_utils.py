# backend/src/prompt_utils.py
from __future__ import annotations
from typing import List, Dict

# ---------- Direction-specific rule blocks ----------
JAX_RULES = """Hard requirements:
• Use only jax.numpy (jnp) and jax.nn (no torch.* anywhere).
• Add imports at top; code must run as a single file.
• Define BOTH:
    def forward(x): ...
    def forward_np(x_np):   # x_np: numpy.ndarray float32 → numpy.ndarray float32
        import numpy as np, jax.numpy as jnp, jax
        key = jax.random.PRNGKey(0)
        x = jnp.asarray(x_np, dtype=jnp.float32)
        y = forward(x)
        return np.asarray(y, dtype=np.float32)

Mapping hints:
• torch.relu → jax.nn.relu; torch.sigmoid → jax.nn.sigmoid; torch.tanh → jax.nn.tanh
• torch.softmax(x, dim=-1) → jax.nn.softmax(x, axis=-1)
• Linear: x @ W + b → jnp.dot(x, W) + b
• torch.manual_seed(0) → key=jax.random.PRNGKey(0)
• .float(), .to(device) → jnp.asarray(..., dtype=jnp.float32)

Pitfalls:
• No leftover torch; keep shapes & dtypes; output code only.
"""

TF_RULES = """Hard requirements:
• Use only tensorflow as tf (no torch.* anywhere).
• Add imports at top; code must run as a single file.
• Define BOTH:
    def forward(x): ...
    def forward_np(x_np):   # x_np: numpy.ndarray float32 → numpy.ndarray float32
        import numpy as np, tensorflow as tf
        tf.random.set_seed(0)
        x = tf.convert_to_tensor(x_np, dtype=tf.float32)
        y = forward(x)
        return y.numpy().astype(np.float32)

Mapping hints:
• torch.relu → tf.nn.relu; torch.sigmoid → tf.nn.sigmoid; torch.tanh → tf.nn.tanh
• torch.softmax(x, dim=-1) → tf.nn.softmax(x, axis=-1)
• Linear: x @ W + b → tf.linalg.matmul(x, W) + b
• torch.manual_seed(0) → tf.random.set_seed(0)
• .float(), .to(device) → tf.cast(..., tf.float32); keep on CPU

Pitfalls:
• No leftover torch; keep shapes & dtypes; output code only.
"""

# Tiny few-shot toy mappings (keep tokens low)
FEWSHOT_USER = "# PyTorch→JAX toy\nimport torch\nx=torch.tensor([1.,2.]); y=torch.relu(x*2)"
FEWSHOT_ASSIST_JAX = "import jax.numpy as jnp\nimport jax\ny=jax.nn.relu(jnp.array([1.,2.])*2)"
FEWSHOT_ASSIST_TF  = "import tensorflow as tf\nx=tf.constant([1.,2.])\ny=tf.nn.relu(x*2)"

def _system(src_fw: str, dst_fw: str) -> str:
    if (src_fw, dst_fw) == ("PyTorch", "JAX"):
        return f"You are translating {src_fw} → {dst_fw}.\n" + JAX_RULES
    if (src_fw, dst_fw) == ("PyTorch", "TensorFlow"):
        return f"You are translating {src_fw} → {dst_fw}.\n" + TF_RULES
    return f"You are a senior ML engineer. Translate {src_fw} → {dst_fw}. Return only runnable code."

def build_messages(src_code: str, src_fw: str, dst_fw: str, style: str) -> List[Dict[str, str]]:
    sys = _system(src_fw, dst_fw)

    if style == "zero-shot":
        shots: List[Dict[str,str]] = []

    elif style == "few-shot":
        shots = [
            {"role":"user","content":FEWSHOT_USER},
            {"role":"assistant","content": FEWSHOT_ASSIST_JAX if dst_fw=="JAX" else FEWSHOT_ASSIST_TF},
        ]

    elif style == "detailed":
        shots = [{"role":"assistant","content":
                  "Follow the rules checklist exactly. No torch. Provide imports. "
                  "Preserve shapes/dtypes. Define forward(x) and forward_np(x_np)."}]

    elif style == "rationale":
        shots = [{"role":"assistant","content":
                  "Think through the module mappings mentally, then output ONLY the final code (no reasoning)."}]

    elif style == "guided-few-shot":
        checklist = (
            "Checklist before returning code:\n"
            "1) No 'torch' tokens; 2) Imports at top; "
            "3) forward(x) + forward_np(x_np) defined; "
            "4) Use float32; 5) Softmax axis=-1 if used; "
            "6) Seed RNG (jax.PRNGKey(0) or tf.random.set_seed(0)); "
            "7) forward_np returns numpy float32."
        )
        shots = [
            {"role":"user","content":FEWSHOT_USER},
            {"role":"assistant","content": FEWSHOT_ASSIST_JAX if dst_fw=="JAX" else FEWSHOT_ASSIST_TF},
            {"role":"assistant","content":checklist},
        ]
    else:
        shots = []

    user = {"role":"user","content": f"Source {src_fw} code:\n\n{src_code}\n\nReturn ONLY the translated {dst_fw} file."}
    return [{"role":"system","content":sys}] + shots + [user]