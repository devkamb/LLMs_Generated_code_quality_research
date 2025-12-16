import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a matrix multiplication, group normalization, leaky ReLU activation, and element-wise sum.
    """
    input_size: int
    hidden_size: int
    num_groups: int
    eps: float = 1e-5
    negative_slope: float = 0.01

    @nn.compact
    def __call__(self, x):
        # Linear layer
        x = nn.Dense(self.hidden_size)(x)
        # GroupNorm expects (batch, ..., channels), so we add a dummy spatial dim
        # to match (batch, 1, channels), then remove it after normalization
        x = x[:, None, :]
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=self.eps)(x)
        x = x[:, 0, :]
        # LeakyReLU
        x = jnp.where(x > 0, x, self.negative_slope * x)
        # Element-wise sum (x + x)
        x = x + x
        return x

batch_size = 1024
input_size = 8192
hidden_size = 8192
num_groups = 512

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, num_groups]