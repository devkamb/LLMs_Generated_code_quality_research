import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication, division, summation, and scaling.
    """
    input_size: int
    hidden_size: int
    scaling_factor: float

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, input_size).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, hidden_size).
        """
        weight = self.param(
            "weight",
            jax.nn.initializers.normal(),
            (self.hidden_size, self.input_size)
        )
        x = jnp.matmul(x, weight.T)  # Gemm
        x = x / 2  # Divide
        x = jnp.sum(x, axis=1, keepdims=True)  # Sum
        x = x * self.scaling_factor  # Scaling
        return x

batch_size   = 1024  
input_size   = 8192  
hidden_size  = 8192 
scaling_factor = 1.5

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, scaling_factor]