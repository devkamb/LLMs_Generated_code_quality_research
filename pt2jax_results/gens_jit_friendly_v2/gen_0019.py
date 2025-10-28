import jax
import jax.numpy as jnp
from jax import lax

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.scaling_factor = scaling_factor

    def forward(self, x):
        x = lax.conv_transpose(x, self.bias, (self.out_channels, self.in_channels), (self.kernel_size, self.kernel_size), 
                                   strides=(self.stride, self.stride), padding=((self.padding, self.padding), (self.padding, self.padding)), 
                                   output_padding=(self.output_padding, self.output_padding))
        x = x + self.bias
        x = jnp.clip(x, 0.0, 1.0)
        x = x * self.scaling_factor
        x = jnp.clip(x, 0.0, 1.0)
        x = x / self.scaling_factor
        return x

batch_size = 128
in_channels = 64  
out_channels = 64  
height = width = 128 
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1)
scaling_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor]