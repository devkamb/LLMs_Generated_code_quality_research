import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    maxpool_kernel_size: int
    maxpool_stride: int
    hardtanh_min: float
    hardtanh_max: float

    def setup(self):
        self.conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding))
        )
        self.maxpool = nn.max_pool

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = self.maxpool(x, window_shape=(self.maxpool_kernel_size, self.maxpool_kernel_size), strides=(self.maxpool_stride, self.maxpool_stride), padding='VALID')
        x = nn.hardtanh(x, min_val=self.hardtanh_min, max_val=self.hardtanh_max)
        x = jnp.mean(x, axis=(2, 3), keepdims=True)
        x = jax.nn.tanh(x)
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride = 1
padding = 1
maxpool_kernel_size = 2
maxpool_stride = 2
hardtanh_min = -1
hardtanh_max = 1

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max]