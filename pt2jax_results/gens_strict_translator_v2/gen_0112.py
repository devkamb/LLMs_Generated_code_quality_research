import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a ReLU activation.
    """
    def __init__(self):
        pass
    
    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies ReLU activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with ReLU applied, same shape as input.
        """
        return jnp.maximum(0, x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed