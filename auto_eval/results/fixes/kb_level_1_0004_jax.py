import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A, B):
        return jnp.matmul(A, B)

N = 4096

def get_inputs():
    A = jnp.random.uniform(-1, 1, (N, N))
    A = (A + A.T) / 2
    B = jnp.random.uniform(-1, 1, (N, N))
    B = (B + B.T) / 2
    return A, B

def get_init_inputs():
    return []