import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    groups: int
    eps: float
    bias: bool = True

    def setup(self):
        self.conv_transpose = nn.ConvTranspose3D(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)),
            use_bias=self.bias
        )
        self.group_norm = nn.GroupNorm(num_groups=self.groups, num_channels=self.out_channels, epsilon=self.eps)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = jax.nn.sigmoid(x) * x  # Swish activation
        x = self.group_norm(x)
        x = jax.nn.hardswish(x)  # HardSwish activation
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
groups = 4
eps = 1e-5

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, eps]