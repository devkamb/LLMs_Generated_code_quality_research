import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a convolution, subtracts a value, applies HardSwish, MaxPool, and Mish activation functions.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        self.conv = jax.nn.Conv(features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.subtract_value = subtract_value
        self.pool = jax.nn.max_pool

    def __call__(self, x):
        x = self.conv(x)
        x = x - self.subtract_value
        x = jax.nn.hardswish(x)
        x = self.pool(x, window_shape=(pool_kernel_size, pool_kernel_size), strides=(pool_kernel_size, pool_kernel_size), padding='VALID')
        x = jax.nn.mish(x)
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height = width = 128
kernel_size = 3
subtract_value = 0.5
pool_kernel_size = 2

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size]