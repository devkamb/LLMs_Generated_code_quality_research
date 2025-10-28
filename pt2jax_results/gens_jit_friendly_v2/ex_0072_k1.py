import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    divide_by: float

    def setup(self):
        self.conv = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')
        self.instance_norm = nn.LayerNorm()

    def __call__(self, x):
        x = self.conv(x)
        x = self.instance_norm(x)
        x = x / self.divide_by
        return x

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