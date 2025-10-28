import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a convolution, adds a bias term, scales, applies sigmoid, and performs group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        self.conv = jax.nn.Conv(conv_features=out_channels, kernel_size=(kernel_size, kernel_size), padding='SAME')
        self.bias = jax.random.normal(jax.random.PRNGKey(0), bias_shape)
        self.scale = jax.random.normal(jax.random.PRNGKey(1), scale_shape)
        self.group_norm = jax.nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)

    def __call__(self, x):
        x = self.conv(x)
        x = x + self.bias
        x = x * self.scale
        x = jax.nn.sigmoid(x)
        x = self.group_norm(x)
        return x

batch_size = 128
in_channels = 8
out_channels = 32
height = width = 256
kernel_size = 3
num_groups = 8
bias_shape = (out_channels, 1, 1)
scale_shape = (out_channels, 1, 1)

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(2), (batch_size, in_channels, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape]