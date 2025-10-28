import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    subtract_value: float
    pool_kernel_size: int

    def setup(self):
        self.conv = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')
        self.pool = nn.max_pool

    def __call__(self, x):
        x = self.conv(x)
        x = x - self.subtract_value
        x = nn.hardswish(x)
        x = self.pool(x, window_shape=(self.pool_kernel_size, self.pool_kernel_size), strides=(self.pool_kernel_size, self.pool_kernel_size), padding='VALID')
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
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size]