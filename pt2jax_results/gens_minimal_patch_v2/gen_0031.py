import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D convolution, scales the output, applies tanh, multiplies by a scaling factor, and applies sigmoid.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape):
        self.conv = jax.nn.Conv3D(out_channels, kernel_size, padding='SAME')
        self.scaling_factor = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.bias = jax.random.normal(jax.random.PRNGKey(1), bias_shape)

    def __call__(self, x):
        x = self.conv(x)
        x = x * self.scaling_factor 
        x = jax.nn.tanh(x)
        x = x * self.bias
        x = jax.nn.sigmoid(x)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 64, 64
kernel_size = 3
scaling_factor = 2
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(2), (batch_size, in_channels, depth, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scaling_factor, bias_shape]