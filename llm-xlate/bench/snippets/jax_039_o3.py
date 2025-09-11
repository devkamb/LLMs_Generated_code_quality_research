import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    x = x.astype(jnp.float32)
    norm = jnp.linalg.norm(x, ord=2, axis=-1, keepdims=True)
    return x / (norm + 1e-12)

def make_params(input_dim: int) -> Dict:
    return {}

