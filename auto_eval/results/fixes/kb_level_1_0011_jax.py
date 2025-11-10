import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return jnp.matmul(A, B)

N = 2048 * 2

def get_inputs() -> list:
    A = jnp.random.uniform(-1, 1, (N, N))
    B = jnp.random.uniform(-1, 1, (N, N))
    return [A, B]

def get_init_inputs() -> list:
    return []