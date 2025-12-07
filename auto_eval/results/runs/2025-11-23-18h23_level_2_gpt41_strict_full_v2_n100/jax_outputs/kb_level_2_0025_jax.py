import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, scales the output, and then applies a minimum operation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    scale_factor: float

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, height, width).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, height, width).
        """
        # Flax Conv expects (N, H, W, C), so we need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True,
        )(x)
        x = x * self.scale_factor
        # Minimum along channel dimension (axis=-1), keepdims=True
        x = jnp.min(x, axis=-1, keepdims=True)  # (N, H, W, 1)
        # Transpose back to (N, C, H, W)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size = 64
in_channels = 64
out_channels = 128
height = width = 256
kernel_size = 3
scale_factor = 2.0

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]