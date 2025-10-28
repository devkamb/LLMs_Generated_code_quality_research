import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0

    def setup(self):
        self.conv = nn.Conv3D(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )

    def __call__(self, x):
        x = self.conv(x)
        x = jax.nn.mish(x)
        x = jax.nn.tanh(x)
        return x

batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 32, 64, 64
kernel_size = 3

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]