import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a convolution, multiplies by a learnable scalar, applies LeakyReLU, and then GELU.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        self.conv = jax.nn.Conv(3, out_channels, kernel_size)  # Assuming 3D convolution
        self.multiplier = jax.random.normal(jax.random.PRNGKey(0), multiplier_shape)

    def __call__(self, x):
        x = self.conv(x)
        x = x * self.multiplier
        x = jax.nn.leaky_relu(x)
        x = jax.nn.gelu(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 64
height, width = 256, 256
kernel_size = 3
multiplier_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, multiplier_shape]