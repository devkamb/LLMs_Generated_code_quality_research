import jax
import jax.numpy as jnp
from jax import random

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.divide_by = divide_by

    def __call__(self, x):
        x = self.conv(x)
        x = self.instance_norm(x)
        x = x / self.divide_by
        return x

    def conv(self, x):
        return jax.nn.conv2d(x, self.out_channels, self.kernel_size, padding='SAME')

    def instance_norm(self, x):
        mean = jnp.mean(x, axis=(1, 2), keepdims=True)
        var = jnp.var(x, axis=(1, 2), keepdims=True)
        return (x - mean) / jnp.sqrt(var + 1e-5)

batch_size = 128
in_channels = 64  
out_channels = 128  
height = width = 128  
kernel_size = 3
divide_by = 2.0

def get_inputs():
    return [jax.random.uniform(random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, divide_by]