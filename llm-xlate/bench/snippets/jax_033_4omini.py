import jax
import jax.numpy as jnp
from typing import Dict

_LAMBDA = 0.5

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    x = x.astype(jnp.float32)
    mask = jnp.abs(x) > _LAMBDA
    return jnp.where(mask, x, jnp.zeros_like(x))

def make_params(input_dim: int) -> Dict:
    return {}
