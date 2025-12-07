import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, adds a value, takes the minimum, applies GELU, and multiplies by a value.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    add_value: float
    multiply_value: float

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels) by default
        # Input is (batch, channels, height, width), so transpose to NHWC
        x = jnp.transpose(x, (0, 2, 3, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding='SAME',
            use_bias=True,
        )(x)
        x = x + self.add_value
        x = jnp.minimum(x, 0.0)
        x = nn.gelu(x)
        x = x * self.multiply_value
        # Transpose back to NCHW
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 128
in_channels = 64
out_channels = 128
height, width = 64, 64
kernel_size = 4
stride = 2
add_value = 0.5
multiply_value = 2.0

def get_inputs():
    # Return a list with a single JAX array of shape (batch, channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, add_value, multiply_value]