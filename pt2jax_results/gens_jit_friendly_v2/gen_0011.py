import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.kernel_size_pool = kernel_size_pool

    def __call__(self, x):
        x = jax.nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')(x)
        x = x - self.subtract1_value
        x = jax.nn.tanh(x)
        x = x - self.subtract2_value
        x = jax.nn.avg_pool(x, window_shape=(self.kernel_size_pool, self.kernel_size_pool), strides=(self.kernel_size_pool, self.kernel_size_pool), padding='VALID')
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3
subtract1_value = 0.5
subtract2_value = 0.2
kernel_size_pool = 2

def get_inputs():
    return [random.uniform(random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool]