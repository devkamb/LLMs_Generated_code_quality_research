import jax
import jax.numpy as jnp

class Model:
    """
    A model that performs an exclusive cumulative sum (does not include the current element).

    Parameters:
        dim (int): The dimension along which to perform the exclusive cumulative sum.
    """

    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x):
        # Create a zeros slice matching the shape of x, but only the first index along self.dim
        zeros_shape = list(x.shape)
        zeros_shape[self.dim] = 1
        zeros = jnp.zeros(zeros_shape, dtype=x.dtype)
        # Concatenate zeros at the start along self.dim
        exclusive_cumsum = jnp.concatenate([zeros, x], axis=self.dim)
        # Remove the last element along self.dim
        exclusive_cumsum = jnp.take(exclusive_cumsum, indices=range(x.shape[self.dim]), axis=self.dim)
        return jnp.cumsum(exclusive_cumsum, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, shape=(batch_size, *input_shape))
    return [x]

def get_init_inputs():
    return [dim]