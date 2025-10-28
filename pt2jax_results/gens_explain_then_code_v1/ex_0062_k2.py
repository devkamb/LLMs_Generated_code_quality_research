import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    dim: int

    def setup(self):
        self.conv = nn.Conv3D(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size), padding='SAME')

    def __call__(self, x):
        x = self.conv(x)
        x = jnp.min(x, axis=self.dim)  # Apply minimum along the specified dimension
        x = jax.nn.softmax(x, axis=1)  # Apply softmax along the channel dimension
        return x

batch_size = 128
in_channels = 3
out_channels = 24  # Increased output channels
D, H, W = 24, 32, 32  # Increased depth
kernel_size = 3
dim = 2  # Dimension along which to apply minimum operation (e.g., depth)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, dim]