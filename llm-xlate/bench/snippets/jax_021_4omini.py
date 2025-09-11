import jax
import jax.numpy as jnp
from typing import Dict

def forward_jax(x: jnp.ndarray, params: Dict) -> jnp.ndarray:
    # PyTorch F.hardsigmoid(x) == clip((x + 3)/6, 0, 1)
    x = x.astype(jnp.float32)
    return jnp.clip((x + 3.0) / 6.0, 0.0, 1.0)

def make_params(input_dim: int) -> Dict:
    return {}
