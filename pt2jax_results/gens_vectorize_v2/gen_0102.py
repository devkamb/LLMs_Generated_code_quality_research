import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        self.conv = jax.nn.Conv(1, out_channels, kernel_size, padding='SAME')
        self.multiplier = jax.random.normal(jax.random.PRNGKey(0), multiplier_shape)
        self.leaky_relu = jax.nn.leaky_relu

    def __call__(self, x):
        x = self.conv(x)
        x = x * self.multiplier
        x = self.leaky_relu(x)
        x = jax.nn.gelu(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 64
height, width = 256, 256
kernel_size = 3
multiplier_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape]