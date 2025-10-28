import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a Softsign activation.
    """
    def __init__(self):
        pass
    
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Softsign activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with Softsign applied, same shape as input.
        """
        return x / (1 + jnp.abs(x))

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed