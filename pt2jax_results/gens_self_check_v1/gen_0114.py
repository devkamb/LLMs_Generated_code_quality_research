import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a Softmax activation.
    """
    def __init__(self):
        pass
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Softmax activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, num_features).

        Returns:
            jnp.ndarray: Output tensor with Softmax applied, same shape as input.
        """
        return jax.nn.softmax(x, axis=1)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed