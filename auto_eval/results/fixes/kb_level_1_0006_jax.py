import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def __call__(self, A, B):
        return jnp.tril(jnp.matmul(A, B))

M = 4096

def get_inputs():
    A = jnp.tril(jnp.random.uniform(size=(M, M)))
    B = jnp.tril(jnp.random.uniform(size=(M, M)))
    return A, B

def get_init_inputs():
    return []