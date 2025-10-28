import jax
import jax.numpy as jnp
from jax import lax

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, num_groups):
        self.conv_transpose = lax.conv_transpose
        self.batch_norm_params = (out_channels,)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups
        self.num_groups = num_groups

    def forward(self, x):
        x = self.conv_transpose(x, self.batch_norm_params, self.kernel_size, self.stride, self.padding)
        x = jax.nn.batch_norm(x, self.batch_norm_params)
        x = jax.nn.tanh(x)
        x = lax.max_pool(x, window_shape=(2, 2), strides=(2, 2), padding='VALID')
        x = jax.nn.group_norm(x, num_groups=self.num_groups)
        return x

batch_size = 512
in_channels = 64  
out_channels = 128  
height = width = 2048  
kernel_size = 5
stride = 1  
padding = 1
groups = 8
num_groups = 8
height, width = 32, 32

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, num_groups]