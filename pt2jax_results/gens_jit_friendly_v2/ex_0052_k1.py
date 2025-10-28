import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        self.kernel_size = kernel_size
        self.bias = jax.random.normal(random.PRNGKey(0), bias_shape)
        self.scale = jax.random.normal(random.PRNGKey(1), scale_shape)
        self.num_groups = num_groups
        self.out_channels = out_channels

    def forward(self, x):
        x = self.conv(x)
        x = x + self.bias
        x = x * self.scale
        x = jax.nn.sigmoid(x)
        x = self.group_norm(x)
        return x

    def conv(self, x):
        return jax.nn.conv(x, self.kernel_size, self.out_channels)

    def group_norm(self, x):
        return jax.nn.group_norm(x, num_groups=self.num_groups)

batch_size = 128
in_channels = 8
out_channels = 32
height = width = 256
kernel_size = (3, 3)
num_groups = 8
bias_shape = (out_channels, 1, 1)
scale_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.normal(random.PRNGKey(2), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape]