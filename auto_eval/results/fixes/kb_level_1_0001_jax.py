import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A, B):
        return jnp.matmul(A, B)

N = 16
M = 1024
K = 2048
L = 768

def get_inputs():
    A = jnp.random.uniform(low=0.0, high=1.0, size=(N, M, K))
    B = jnp.random.uniform(low=0.0, high=1.0, size=(K, L))
    return A, B

def get_init_inputs():
    return []