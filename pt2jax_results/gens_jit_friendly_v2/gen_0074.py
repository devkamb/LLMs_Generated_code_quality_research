import jax
import jax.numpy as jnp
from jax import lax

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.min_value = min_value
        self.divisor = divisor
        self.in_channels = in_channels
        self.out_channels = out_channels

    def forward(self, x):
        x = lax.conv_transpose(
            x,
            jnp.ones((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size, self.kernel_size)),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )
        x = jnp.maximum(x, self.min_value)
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
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, min_value, divisor]