import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.subtract_value = subtract_value
        self.pool_kernel_size = pool_kernel_size

    def __call__(self, x):
        x = jax.nn.Conv(x, self.out_channels, self.kernel_size)(x)
        x = x - self.subtract_value
        x = jax.nn.hardswish(x)
        x = jax.nn.max_pool(x, self.pool_kernel_size, self.pool_kernel_size)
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