import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Layer Normalization.
    """
    def __init__(self, normalized_shape: tuple):
        """
        Initializes the LayerNorm layer.

        Args:
            normalized_shape (tuple): Shape of the input tensor to be normalized.
        """
        self.normalized_shape = normalized_shape

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Layer Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (*, normalized_shape).

        Returns:
            jnp.ndarray: Output tensor with Layer Normalization applied, same shape as input.
        """
        mean = jnp.mean(x, axis=(-1,), keepdims=True)
        variance = jnp.var(x, axis=(-1,), keepdims=True)
        return (x - mean) / jnp.sqrt(variance + 1e-5)

batch_size = 16
features = 64
dim1 = 256
dim2 = 256

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [(features, dim1, dim2)]