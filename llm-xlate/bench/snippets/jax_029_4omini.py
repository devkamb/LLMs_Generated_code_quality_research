import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    x = x.astype(jnp.float32)
    # logsigmoid(x) = -softplus(-x)
    return -jax.nn.softplus(-x)

def make_params(input_dim: int) -> Dict:
    return {}
