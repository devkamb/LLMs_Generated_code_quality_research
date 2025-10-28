import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    scaling_factor: float
    bias_shape: tuple

    def setup(self):
        self.conv = nn.Conv3D(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size), padding='SAME')
        self.scaling_factor = self.param('scaling_factor', nn.initializers.normal(), self.bias_shape)
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv(x)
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