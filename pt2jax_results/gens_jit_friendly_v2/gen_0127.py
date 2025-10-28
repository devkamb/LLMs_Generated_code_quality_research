import jax
import jax.numpy as jnp
from jax import random
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    eps: float = 1e-5
    momentum: float = 0.1

    def setup(self):
        self.conv = nn.Conv(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size), padding='SAME')
        self.bn = nn.BatchNorm(use_running_average=False, epsilon=self.eps, momentum=self.momentum)

    def __call__(self, x):
        x = self.conv(x)
        x = jax.nn.tanh(jax.nn.softplus(x)) * x
        x = self.bn(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3

def get_inputs():
    return [jax.random.uniform(random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]