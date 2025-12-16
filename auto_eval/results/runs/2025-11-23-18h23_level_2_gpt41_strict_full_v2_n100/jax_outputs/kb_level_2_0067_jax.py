import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model implementing the pattern "Gemm_Sigmoid_Scaling_ResidualAdd".
    """
    input_size: int
    hidden_size: int
    scaling_factor: float

    @nn.compact
    def __call__(self, x):
        """
        Forward pass of the model.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, input_size).

        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, hidden_size).
        """
        x = nn.Dense(self.hidden_size)(x)
        original_x = x
        x = jax.nn.sigmoid(x)
        x = x * self.scaling_factor
        x = x + original_x
        return x

batch_size = 1024
input_size = 8192
hidden_size = 8192
scaling_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, scaling_factor]