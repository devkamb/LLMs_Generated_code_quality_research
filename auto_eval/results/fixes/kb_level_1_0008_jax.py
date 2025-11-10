import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A: jnp.ndarray, B: jnp.ndarray) -> jnp.ndarray:
        return jnp.matmul(A, B.T)

M = 2048  # 1024 * 2
K = 8192  # 4096 * 2
N = 4096  # 2048 * 2

def get_inputs():
    A = jnp.random.uniform(-1, 1, (M, K))
    B = jnp.random.uniform(-1, 1, (N, K))
    return A, B

def get_init_inputs():
    return []