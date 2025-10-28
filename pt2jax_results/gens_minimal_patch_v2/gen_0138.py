import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a matrix multiplication, scales the result, adds a residual connection, clamps the output,
    applies LogSumExp, and finally applies the Mish activation function.
    """
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        self.matmul = jax.nn.Dense(hidden_size)  # Changed from nn.Linear to jax.nn.Dense
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

    def __call__(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, hidden_size).
        """
        x = self.matmul(x)
        x = x * self.scale_factor
        x = x + x
        x = jnp.clip(x, self.clamp_min, self.clamp_max)  # Changed from torch.clamp to jnp.clip
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)  # Changed from torch.logsumexp to jax.scipy.special.logsumexp
        x = x * jax.nn.mish(x)  # Mish activation
        return x

batch_size = 1024
input_size = 8192
hidden_size = 8192
scale_factor = 2.0
clamp_min = -10.0
clamp_max = 10.0

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]  # Changed from torch.rand to jnp.random.rand

def get_init_inputs():
    return [input_size, hidden_size, scale_factor, clamp_min, clamp_max]