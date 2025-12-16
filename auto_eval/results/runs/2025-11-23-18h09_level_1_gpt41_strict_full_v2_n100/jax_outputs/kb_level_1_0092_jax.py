import jax
import jax.numpy as jnp

class Model:
    """
    A model that performs a masked cumulative sum, only summing elements that satisfy a condition.

    Parameters:
        dim (int): The dimension along which to perform the masked cumulative sum.
    """

    def __init__(self, dim):
        self.dim = dim

    def __call__(self, x, mask):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, *input_shape).
            mask (jnp.ndarray): Boolean mask of the same shape as x.

        Returns:
            jnp.ndarray: Cumulative sum of elements where mask is True.
        """
        # mask is boolean, so x * mask will zero out elements where mask is False
        return jnp.cumsum(x * mask, axis=self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.uniform(key1, shape=(batch_size, *input_shape))
    mask = jax.random.randint(key2, shape=x.shape, minval=0, maxval=2).astype(bool)
    return [x, mask]

def get_init_inputs():
    return [dim]