import jax
import jax.numpy as jnp
from jax import random

class Model:
    """
    Simple model that performs a convolution, applies ReLU, and adds a bias term.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        self.conv_weights = random.normal(random.PRNGKey(0), (out_channels, in_channels, kernel_size, kernel_size))
        self.bias = random.normal(random.PRNGKey(1), bias_shape)

    def __call__(self, x):
        x = self.conv(x)
        x = jax.nn.relu(x)
        x = x + self.bias
        return x

    def conv(self, x):
        return jax.lax.conv_general_dilated(
            x,
            self.conv_weights,
            window_strides=(1, 1),
            padding='SAME',
            dimension_numbers=('NCHW', 'OIHW', 'NCHW')
        )

batch_size = 128
in_channels  = 64  
out_channels = 128  
height = width = 128
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [random.normal(random.PRNGKey(2), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]