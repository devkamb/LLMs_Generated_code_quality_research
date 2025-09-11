# bench/snippets/jax_023_4omini.py
import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    """
    JAX equivalent of PyTorch F.elu(x).
    """
    x = x.astype(jnp.float32)
    return jax.nn.elu(x)

def make_params(input_dim: int) -> Dict:
    # No parameters for ELU
    return {}
