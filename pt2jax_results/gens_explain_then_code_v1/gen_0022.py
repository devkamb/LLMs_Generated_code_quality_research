import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    output_padding: int
    pool_kernel_size: int
    clamp_min: float
    clamp_max: float

    def setup(self):
        self.avg_pool = nn.avg_pool3d(kernel_size=self.pool_kernel_size, strides=self.pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)),
            output_padding=(self.output_padding, self.output_padding, self.output_padding)
        )
        self.scale = self.param('scale', nn.initializers.ones, (1, self.out_channels, 1, 1, 1))

    def __call__(self, x):
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c, -1)  # flatten spatial dims
        x = nn.softmax(x, axis=2)
        x = x.reshape(b, c, d, h, w)
        x = x * self.scale
        return x

batch_size = 32
in_channels = 32
out_channels = 64
depth, height, width = 32, 64, 64
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
clamp_min = 0.0
clamp_max = 1.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max]