import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        self.kernel_size = kernel_size
        self.stride = stride
        self.out_channels = out_channels
        self.num_groups = num_groups

    def __call__(self, x):
        x = jax.nn.ConvTranspose(
            x,
            self.out_channels,
            self.kernel_size,
            strides=self.stride
        )
        x = jax.nn.gelu(x)
        x = jax.nn.GroupNorm(num_groups=self.num_groups)(x)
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