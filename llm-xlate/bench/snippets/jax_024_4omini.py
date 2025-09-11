# bench/snippets/jax_024_4omini.py
import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    JAX equivalent of PyTorch F.celu(x).
    """
    x = x.astype(jnp.float32)
    return jax.nn.celu(x)

def make_params(input_dim: int) -> Dict:
    # No parameters for CELU
    return {}
