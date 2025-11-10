import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A, B):
        A_diag = jnp.diag(A)
        return A_diag @ B

M = 4096
N = 4096

def get_inputs():
    A = jnp.random.uniform(low=0.0, high=1.0, size=(N,))
    B = jnp.random.uniform(low=0.0, high=1.0, size=(N, M))
    return A, B

def get_init_inputs():
    return []