import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    # Identity (no dropout in eval)
    return jnp.array(x, dtype=jnp.float32)

def make_params(input_dim: int) -> Dict:
    return {}
