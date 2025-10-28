import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a LogSoftmax activation.
    """
    def __init__(self, dim: int = 1):
        self.dim = dim
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies LogSoftmax activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, dim).

        Returns:
            jnp.ndarray: Output tensor with LogSoftmax applied, same shape as input.
        """
        return jax.nn.log_softmax(x, axis=self.dim)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed