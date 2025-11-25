import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a SELU activation.
    """
    def __init__(self):
        pass

    def __call__(self, x):
        """
        Applies SELU activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with SELU applied, same shape as input.
        """
        # SELU constants from the original paper
        alpha = 1.6732632423543772
        scale = 1.0507009873554805
        return scale * jnp.where(x > 0, x, alpha * (jnp.exp(x) - 1))

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed