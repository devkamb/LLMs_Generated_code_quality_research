import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    x = x.astype(jnp.float32)
    return jax.nn.leaky_relu(x, negative_slope=0.01)

def make_params(input_dim: int) -> Dict:
    return {}
