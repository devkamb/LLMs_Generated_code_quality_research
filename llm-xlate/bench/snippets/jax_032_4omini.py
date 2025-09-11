import jax
import jax.numpy as jnp
from typing import Dict

_LAMBDA = 0.5

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    x = x.astype(jnp.float32)
    ax = jnp.abs(x)
    mag = jnp.maximum(ax - _LAMBDA, 0.0)
    return jnp.sign(x) * mag

def make_params(input_dim: int) -> Dict:
    return {}
