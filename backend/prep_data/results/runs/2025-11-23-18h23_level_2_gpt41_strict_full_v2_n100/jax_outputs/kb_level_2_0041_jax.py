import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies Mish activation, and then applies Tanh activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0

    @nn.compact
    def __call__(self, x):
        # Flax Conv3D expects (batch, D, H, W, C), so we need to transpose
        # Input x: (batch, in_channels, D, H, W)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (batch, D, H, W, C)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            use_bias=True,
        )(x)
        # Mish activation: x * tanh(softplus(x))
        x = x * jnp.tanh(jax.nn.softplus(x))
        x = jnp.tanh(x)
        # Transpose back to (batch, out_channels, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
in_channels = 32
out_channels = 64
D, H, W = 32, 64, 64
kernel_size = 3

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, D, H, W))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]