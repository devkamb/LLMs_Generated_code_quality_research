import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs L2 normalization.
    """
    def __init__(self):
        """
        Initializes the L2Norm layer.

        Args:
            dim (int): Dimension along which to normalize.
        """
        pass

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies L2 normalization to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (*, dim, *).

        Returns:
            jnp.ndarray: Output tensor with L2 normalization applied, same shape as input.
        """
        return x / jnp.linalg.norm(x, ord=2, axis=1, keepdims=True)

batch_size = 32768
# choose dim so total <2^31
dim = 65535

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []