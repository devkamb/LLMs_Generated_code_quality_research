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
        exclusive_cumsum = jnp.concatenate((jnp.zeros_like(x.take(0, axis=self.dim).reshape((-1,) + (1,) * (x.ndim - 1))), x), axis=self.dim)[:-1]
        return jnp.cumsum(exclusive_cumsum, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [jnp.random.rand(batch_size, *input_shape)]

def get_init_inputs():
    return [dim]