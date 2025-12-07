import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a HardSigmoid activation.
    """
    @nn.compact
    def __call__(self, x):
        """
        Applies HardSigmoid activation to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of any shape.

        Returns:
            jnp.ndarray: Output tensor with HardSigmoid applied, same shape as input.
        """
        # HardSigmoid: clip((x + 3) / 6, 0, 1)
        return jnp.clip((x + 3.0) / 6.0, 0.0, 1.0)

batch_size = 4096
dim = 393216

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, dim))
    return [x]

def get_init_inputs():
    return []  # No special initialization inputs needed