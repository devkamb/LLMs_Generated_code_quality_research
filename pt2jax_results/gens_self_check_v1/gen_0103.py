import jax
import jax.numpy as jnp

class Model:
    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x):
        return jnp.cumsum(x.flip(self.dim), axis=self.dim).flip(self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, *input_shape))]

def get_init_inputs():
    return [dim]