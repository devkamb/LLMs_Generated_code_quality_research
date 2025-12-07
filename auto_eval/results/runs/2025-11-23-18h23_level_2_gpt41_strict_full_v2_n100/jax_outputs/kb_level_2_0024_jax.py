import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, takes the minimum with a constant, adds a bias term, and multiplies by a scaling factor.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    constant_value: float
    bias_shape: tuple
    scaling_factor: float

    @nn.compact
    def __call__(self, x):
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=False,
        )
        x = conv(x)
        x = jnp.minimum(x, self.constant_value)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        x = x * self.scaling_factor
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height = width = 128
kernel_size = 3
constant_value = 0.5
bias_shape = (out_channels, 1, 1)
scaling_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor]