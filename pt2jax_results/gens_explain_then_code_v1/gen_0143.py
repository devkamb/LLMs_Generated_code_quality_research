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

    def setup(self):
        self.fc = nn.Dense(self.hidden_size)
        self.gn = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.hidden_size, epsilon=self.eps)
        self.leaky_relu = nn.leaky_relu

    def __call__(self, x):
        """
        Performs the forward pass of the model.

        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, hidden_size).
        """
        x = self.fc(x)
        x = self.gn(x)
        x = self.leaky_relu(x, negative_slope=self.negative_slope)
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