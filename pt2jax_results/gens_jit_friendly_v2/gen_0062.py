import jax
import jax.numpy as jnp

class Model:
    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x):
        exclusive_cumsum = jnp.concatenate((jnp.zeros_like(x.take(0, axis=self.dim).reshape((-1,) + (1,) * (x.ndim - 1))), x), axis=self.dim)[:-1]
        return jnp.cumsum(exclusive_cumsum, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size,) + input_shape)]

def get_init_inputs():
    return [dim]