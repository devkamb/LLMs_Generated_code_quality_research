import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        self.kernel_size = kernel_size
        self.scaling_factor = random.normal(random.PRNGKey(0), bias_shape)
        self.bias = random.normal(random.PRNGKey(1), bias_shape)

    def __call__(self, x):
        x = jax.nn.Conv3D(self.out_channels, self.kernel_size)(x)
        x = x * self.scaling_factor
        x = jax.nn.tanh(x)
        x = x * self.bias
        x = jax.nn.sigmoid(x)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 64, 64
kernel_size = 3
scaling_factor = 2
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scaling_factor, bias_shape]