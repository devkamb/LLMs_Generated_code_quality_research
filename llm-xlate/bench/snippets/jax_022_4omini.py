# bench/snippets/jax_022_4omini.py
import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    JAX equivalent of PyTorch F.softplus(x).
    """
    x = x.astype(jnp.float32)
    # jax.nn.softplus is numerically-stable; keep it explicit for clarity.
    return jax.nn.softplus(x)

def make_params(input_dim: int) -> Dict:
    # No parameters for this op
    return {}
