import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a transposed convolution, followed by max pooling, hardtanh activation, mean operation, and tanh activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        self.conv_transpose = jax.nn.ConvTranspose(in_channels, out_channels, kernel_size, strides=stride, padding=padding)
        self.maxpool = jax.nn.MaxPool(maxpool_kernel_size, strides=maxpool_stride)
        self.hardtanh = jax.nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)

    def __call__(self, x):
        x = self.conv_transpose(x)
        x = self.maxpool(x)
        x = self.hardtanh(x)
        x = jnp.mean(x, axis=(2, 3), keepdims=True)
        x = jnp.tanh(x)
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