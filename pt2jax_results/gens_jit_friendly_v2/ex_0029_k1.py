import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.min_value = min_value
        self.divisor = divisor
        self.out_channels = out_channels

    def conv_transpose(self, x):
        return jax.nn.conv_transpose(
            x,
            self.out_channels,
            self.kernel_size,
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jnp.clip(x, a_min=self.min_value, a_max=None)
        x = x / self.divisor
        return x

batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 24, 48, 48
kernel_size = 3
stride = 2
padding = 1
min_value = -1.0
divisor = 2.0

def get_inputs():
    return [jax.random.uniform(random.PRNGKey(0), (batch_size, in_channels, depth, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, min_value, divisor]