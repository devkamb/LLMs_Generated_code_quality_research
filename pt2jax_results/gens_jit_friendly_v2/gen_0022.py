import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        self.avg_pool = jax.nn.avg_pool3d
        self.conv_transpose = jax.nn.conv_transpose
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = jnp.ones((1, out_channels, 1, 1, 1))

    def __call__(self, x):
        x = self.avg_pool(x, pool_kernel_size=(pool_kernel_size, pool_kernel_size, pool_kernel_size), strides=(1, stride, stride), padding=((0, 0), (padding, padding), (padding, padding)))
        x = self.conv_transpose(x, self.scale.shape, kernel_size=(kernel_size, kernel_size, kernel_size), strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)), output_padding=(output_padding, output_padding, output_padding))
        x = jnp.clip(x, self.clamp_min, self.clamp_max)
        b, c, d, h, w = x.shape
        x = x.reshape(b, c, -1)  # flatten spatial dims
        x = jax.nn.softmax(x, axis=2)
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