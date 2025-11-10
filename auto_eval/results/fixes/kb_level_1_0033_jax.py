import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return jnp.einsum('bmk,bkn->bmn', A, B)

batch_size = 128
m = 128 * 4
k = 256 * 4
n = 512 * 4

def get_inputs() -> tuple:
    A = jnp.random.uniform(-1, 1, (batch_size, m, k))
    B = jnp.random.uniform(-1, 1, (batch_size, k, n))
    return A, B

def get_init_inputs() -> list:
    return []