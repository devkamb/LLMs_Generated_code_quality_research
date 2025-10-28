import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: tuple
    padding: tuple
    output_padding: tuple
    sum_weight: float
    norm_shape: tuple
    pool_kernel_size: tuple

    def setup(self):
        self.conv_transpose = nn.ConvTranspose3D(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            output_padding=self.output_padding
        )
        self.sum_weight = self.param('sum_weight', nn.initializers.constant(self.sum_weight), (1, self.out_channels, 1, 1, 1))

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x + self.sum_weight
        x = nn.LayerNorm()(x)
        x = nn.avg_pool3d(x, window_shape=self.pool_kernel_size, strides=self.pool_kernel_size)
        x = nn.gelu(x)
        return x

batch_size = 32
in_channels = 32
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = (3, 3, 3)
stride = (2, 2, 2)
padding = (1, 1, 1)
output_padding = (1, 1, 1)
sum_weight = 1.0
norm_shape = (out_channels,)
pool_kernel_size = (2, 2, 2)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size]