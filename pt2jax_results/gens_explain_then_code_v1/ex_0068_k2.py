import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, applies minimum operation, Tanh, and another Tanh.
    """
    in_channels: int
    out_channels: int
    kernel_size: int

    def setup(self):
        self.conv = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')

    def __call__(self, x):
        x = self.conv(x)
        x = jnp.min(x, axis=1, keepdims=True)  # Apply minimum operation along the channel dimension
        x = jax.nn.tanh(x)
        x = jax.nn.tanh(x)
        return x

batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]