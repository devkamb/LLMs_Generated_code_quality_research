import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication, scales the result, adds a residual connection, clamps the output,
    applies LogSumExp, and finally applies the Mish activation function.
    """
    input_size: int
    hidden_size: int
    scale_factor: float
    clamp_min: float
    clamp_max: float

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, hidden_size).
        """
        x = nn.Dense(self.hidden_size)(x)
        x = x * self.scale_factor
        x = x + x
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        x = jax.nn.logsumexp(x, axis=1, keepdims=True)
        x = x * mish(x)
        return x

def mish(x):
    return x * jnp.tanh(jax.nn.softplus(x))

batch_size = 1024
input_size = 8192
hidden_size = 8192
scale_factor = 2.0
clamp_min = -10.0
clamp_max = 10.0

def get_inputs():
    return [jnp.random.rand(batch_size, input_size).astype(jnp.float32)]

def get_init_inputs():
    return [input_size, hidden_size, scale_factor, clamp_min, clamp_max]