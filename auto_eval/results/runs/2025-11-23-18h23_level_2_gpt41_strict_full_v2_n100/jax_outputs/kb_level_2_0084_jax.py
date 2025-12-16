import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a matrix multiplication, divides by a scalar, and applies GELU activation.
    """
    input_size: int
    output_size: int
    divisor: float

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, input_size).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, output_size).
        """
        x = nn.Dense(self.output_size)(x)
        x = x / self.divisor
        x = nn.gelu(x)
        return x

batch_size = 1024
input_size = 8192
output_size = 8192
divisor = 10.0

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, output_size, divisor]