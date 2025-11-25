import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    multiplier_shape: tuple

    def setup(self):
        self.conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=True
        )
        self.multiplier = self.param(
            'multiplier',
            nn.initializers.normal(),
            self.multiplier_shape
        )
        self.leaky_relu = nn.leaky_relu

    def __call__(self, x):
        x = self.conv(x)
        x = x * self.multiplier
        x = self.leaky_relu(x)
        x = nn.gelu(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 64
height, width = 256, 256
kernel_size = 3
multiplier_shape = (out_channels, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape]