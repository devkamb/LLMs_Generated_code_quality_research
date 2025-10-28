import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    subtract1_value: float
    subtract2_value: float
    kernel_size_pool: int

    def setup(self):
        self.conv = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')
        self.avgpool = nn.avg_pool

    def __call__(self, x):
        x = self.conv(x)
        x = x - self.subtract1_value
        x = jax.nn.tanh(x)
        x = x - self.subtract2_value
        x = self.avgpool(x, window_shape=(self.kernel_size_pool, self.kernel_size_pool), strides=(self.kernel_size_pool, self.kernel_size_pool), padding='VALID')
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
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool]