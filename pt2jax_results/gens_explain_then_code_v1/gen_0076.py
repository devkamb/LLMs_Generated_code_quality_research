import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    scale1: float
    scale2: float
    bias_shape: tuple

    def setup(self):
        self.conv_transpose = nn.ConvTranspose3D(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding))
        )
        self.scale1 = self.scale1
        self.bias = self.param('bias', nn.initializers.normal(), self.bias_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x * self.scale1
        x = nn.avg_pool(x, window_shape=(2, 2, 2), strides=(2, 2, 2), padding='VALID')
        x = x + self.bias
        x = x * self.scale2
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale1 = 0.5
scale2 = 1.0
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]