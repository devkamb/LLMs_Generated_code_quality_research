import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.weights = random.normal(random.PRNGKey(0), (out_channels, in_channels, kernel_size, kernel_size))

    def forward(self, x):
        x = self.convolve(x)
        x = x * self.scale_factor
        x = jnp.min(x, axis=1, keepdims=True)  # Minimum along channel dimension
        return x

    def convolve(self, x):
        batch_size, in_channels, height, width = x.shape
        out_height = height - self.kernel_size + 1
        out_width = width - self.kernel_size + 1
        x_unf = jax.lax.conv_general_dilated(
            x,
            self.weights,
            window_strides=(1, 1),
            padding='VALID',
            dimension_numbers=('NCHW', 'OIHW', 'NCHW')
        )
        return x_unf

batch_size = 64
in_channels = 64
out_channels = 128
height = width = 256
kernel_size = 3
scale_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]