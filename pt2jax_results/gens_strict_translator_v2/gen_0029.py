import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a 3D transposed convolution, applies Swish activation, 
    group normalization, and then HardSwish activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        self.conv_transpose = jax.nn.ConvTranspose3D(in_channels, out_channels, kernel_size, strides=(stride, stride, stride), padding=((padding, padding), (padding, padding), (padding, padding)), use_bias=bias)
        self.group_norm = jax.nn.GroupNorm(num_groups=groups, num_channels=out_channels, epsilon=eps)

    def forward(self, x):
        x = self.conv_transpose(x)
        x = jax.nn.sigmoid(x) * x  # Swish activation
        x = self.group_norm(x)
        x = jax.nn.hardswish(x)  # HardSwish activation
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
groups = 4
eps = 1e-5

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups, eps]