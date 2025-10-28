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

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Layer Normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (*, normalized_shape).

        Returns:
            jnp.ndarray: Output tensor with Layer Normalization applied, same shape as input.
        """
        return jax.nn.layer_norm(x, self.normalized_shape)

batch_size = 16
features = 64
dim1 = 256
dim2 = 256

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [(features, dim1, dim2)]