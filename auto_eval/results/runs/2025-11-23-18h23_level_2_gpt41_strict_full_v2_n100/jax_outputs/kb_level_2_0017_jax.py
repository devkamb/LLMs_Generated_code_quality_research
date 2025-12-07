import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, applies minimum operation, Tanh, and another Tanh.
    """
    in_channels: int
    out_channels: int
    kernel_size: int

    @nn.compact
    def __call__(self, x):
        # Flax Conv expects (N, H, W, C), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True,
        )(x)
        # After conv: (N, H, W, out_channels)
        # Min along channel dimension (axis=-1)
        x = jnp.min(x, axis=-1, keepdims=True)  # (N, H, W, 1)
        x = jnp.tanh(x)
        x = jnp.tanh(x)
        # Transpose back to (N, 1, H, W)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 128
in_channels = 16
out_channels = 64
height = width = 256
kernel_size = 3

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]