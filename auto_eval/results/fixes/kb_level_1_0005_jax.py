import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass
    
    def __call__(self, A, B):
        return jnp.triu(jnp.matmul(A, B))

N = 4096

def get_inputs():
    A = jnp.triu(jnp.random.uniform(size=(N, N)))
    B = jnp.triu(jnp.random.uniform(size=(N, N)))
    return A, B

def get_init_inputs():
    return []