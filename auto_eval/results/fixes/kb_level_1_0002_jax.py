import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    def setup(self):
        pass

    def __call__(self, A, B):
        return jnp.einsum("bijl,lk->bijk", A, B)

# Test code
b = 8
i = 256
j = 512
l = 256
k = 768

def get_inputs():
    A = jnp.random.uniform(low=0.0, high=1.0, size=(b, i, j, l))
    B = jnp.random.uniform(low=0.0, high=1.0, size=(l, k))
    return A, B

def get_init_inputs():
    return []