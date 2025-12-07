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
        # Reverse along the specified dimension
        x_reversed = jnp.flip(x, axis=self.dim)
        # Cumulative sum along the specified dimension
        cumsum = jnp.cumsum(x_reversed, axis=self.dim)
        # Reverse back along the same dimension
        return jnp.flip(cumsum, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, shape=(batch_size, *input_shape))
    return [x]

def get_init_inputs():
    return [dim]