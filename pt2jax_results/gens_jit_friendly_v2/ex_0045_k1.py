import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that finds the index of the minimum value along a specified dimension.
    """
    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to perform argmin on.

        Args:
            dim (int): Dimension along which to find the minimum value.
        """
        self.dim = dim

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Finds the index of the minimum value along the specified dimension.

        Args:
            x (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Tensor containing the indices of the minimum values along the specified dimension.
        """
        return jnp.argmin(x, axis=self.dim)

batch_size = 128
dim1 = 4096
dim2 = 4095
dim = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim1, dim2))
    return [x]

def get_init_inputs():
    return [dim]