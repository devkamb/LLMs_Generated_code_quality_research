import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return jnp.matmul(A, B)

M = 256 * 8
K = 131072 * 8

def get_inputs() -> tuple[jnp.ndarray, jnp.ndarray]:
    A = jnp.random.uniform(low=0.0, high=1.0, size=(M, K))
    B = jnp.random.uniform(low=0.0, high=1.0, size=(K, 1))
    return A, B

def get_init_inputs() -> list:
    return []