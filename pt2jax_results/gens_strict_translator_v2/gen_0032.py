import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a convolution, applies ReLU, and adds a bias term.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        self.conv = jax.nn.Conv(conv_features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)

    def __call__(self, x):
        x = self.conv(x)
        x = jax.nn.relu(x)
        x = x + self.bias
        return x

batch_size = 128
in_channels  = 64  
out_channels = 128  
height = width = 128
kernel_size = 3
bias_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]