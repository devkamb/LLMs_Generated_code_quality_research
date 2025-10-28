import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.maxpool_kernel_size = maxpool_kernel_size
        self.maxpool_stride = maxpool_stride
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

    def __call__(self, x):
        x = jax.nn.conv_transpose(x, self.out_channels, self.kernel_size, strides=self.stride, padding=self.padding)
        x = jax.nn.max_pool(x, window_shape=(self.maxpool_kernel_size, self.maxpool_kernel_size), strides=(self.maxpool_stride, self.maxpool_stride))
        x = jax.nn.hardtanh(x, min_val=self.hardtanh_min, max_val=self.hardtanh_max)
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