import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Max reduction over a specific dimension.
    """
    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to reduce over.

        Args:
            dim (int): The dimension to reduce over.
        """
        self.dim = dim

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Max reduction over the specified dimension to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor.

        Returns:
            jnp.ndarray: Output tensor after Max reduction over the specified dimension.
        """
        return jnp.max(x, axis=self.dim)

batch_size = 128
dim1 = 4096
dim2 = 4095

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim1, dim2))
    return [x]

def get_init_inputs():
    return [1]  # Example, change to desired dimension