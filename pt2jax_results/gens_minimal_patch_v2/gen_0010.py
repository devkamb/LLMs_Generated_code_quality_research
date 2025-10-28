import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs Frobenius norm normalization.
    """
    def __init__(self):
        """
        Initializes the Frobenius norm normalization layer.
        """
        pass

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Frobenius norm normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of arbitrary shape.

        Returns:
            jnp.ndarray: Output tensor with Frobenius norm normalization applied, same shape as input.
        """
        norm = jnp.linalg.norm(x, ord='fro')
        return x / norm

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return []