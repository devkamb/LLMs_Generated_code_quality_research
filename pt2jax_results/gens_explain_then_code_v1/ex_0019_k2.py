import jax
import jax.numpy as jnp

class Model:
    def __init__(self):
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
    A = jax.random.uniform(jax.random.PRNGKey(0), (b, i, j, l))
    B = jax.random.uniform(jax.random.PRNGKey(1), (l, k))
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed