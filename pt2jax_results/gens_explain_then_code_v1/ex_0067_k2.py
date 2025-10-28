import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    groups: int
    num_groups: int

    def setup(self):
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride)
        )
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.out_channels)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jax.nn.gelu(x)
        x = self.group_norm(x)
        return x

batch_size = 128  
in_channels = 64  
out_channels = 64  
height = width = 256  
kernel_size = 3
stride = 1
groups = 8
num_groups = 8

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, groups, num_groups]