import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs an ELU activation.
    """
    alpha: float = 1.0

    @nn.compact
    def __call__(self, x):
        """
        Applies ELU activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with ELU applied, same shape as input.
        """
        return jnp.where(x > 0, x, self.alpha * (jnp.exp(x) - 1))

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return [1.0]  # Provide alpha value for initialization