import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.sum_weight = sum_weight
        self.norm_shape = norm_shape
        self.pool_kernel_size = pool_kernel_size
        self.conv_transpose = jax.nn.ConvTranspose3D(out_channels, kernel_size, strides=stride, padding=padding, output_padding=output_padding)
        self.layer_norm = jax.nn.LayerNorm(norm_shape)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = x + self.sum_weight
        x = self.layer_norm(x)
        x = jax.nn.avg_pool3d(x, self.pool_kernel_size, strides=self.pool_kernel_size)
        x = jax.nn.gelu(x)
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