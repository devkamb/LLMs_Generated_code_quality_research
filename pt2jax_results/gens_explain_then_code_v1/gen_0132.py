import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int

    def setup(self):
        self.conv = nn.Conv3D(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size), strides=(self.stride, self.stride, self.stride), padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)))
        self.max_pool = nn.max_pool3d(kernel_size=(2, 2, 2), strides=(2, 2, 2), padding='VALID')

    def __call__(self, x):
        x = self.conv(x)
        x = self.max_pool(x)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)
        x = jax.nn.relu(x)
        return x

batch_size = 4
in_channels = 32
out_channels = 64
depth, height, width = 32, 128, 128
kernel_size = 3
stride = 1
padding = 1

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]