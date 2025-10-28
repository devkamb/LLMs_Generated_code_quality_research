import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.multiplier = multiplier
        self.in_channels = in_channels
        self.out_channels = out_channels

    def conv_transpose(self, x):
        return jax.nn.conv_transpose(
            x,
            self.out_channels,
            self.kernel_size,
            strides=(self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding)),
            output_padding=(self.output_padding, self.output_padding)
        )

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x * self.multiplier
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # First global average pooling
        x = jnp.mean(x, axis=(2, 3), keepdims=True)  # Second global average pooling
        return x

batch_size = 16
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
multiplier = 0.5

def get_inputs():
    return [random.normal(random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier]