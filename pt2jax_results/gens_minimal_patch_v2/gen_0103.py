import jax
import jax.numpy as jnp

class Model:
    """
    A model that performs a reverse cumulative sum operation along a specified dimension.

    Parameters:
        dim (int): The dimension along which to perform the reverse cumulative sum.
    """

    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x):
        return jnp.cumsum(jnp.flip(x, axis=self.dim), axis=self.dim)[..., ::-1]

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jnp.random.rand(batch_size, *input_shape)]

def get_init_inputs():
    return [dim]