import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, adds a bias term, scales, applies sigmoid, and performs group normalization.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int
    bias_shape: tuple
    scale_shape: tuple

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=False,
            padding='SAME'
        )(x)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        scale = self.param('scale', nn.initializers.normal(), self.scale_shape)
        x = x + bias
        x = x * scale
        x = jax.nn.sigmoid(x)
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=1e-5)(x)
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
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape]