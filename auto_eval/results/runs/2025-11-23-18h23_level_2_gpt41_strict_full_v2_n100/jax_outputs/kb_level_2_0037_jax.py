import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, max pooling, log sum exp, and ReLU activation.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int

    @nn.compact
    def __call__(self, x):
        # Flax Conv3D expects (batch, D, H, W, C), so we need to transpose
        # Input: (batch, in_channels, D, H, W) -> (batch, D, H, W, in_channels)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            use_bias=True,
        )(x)
        # MaxPool3D: kernel_size=2, stride=2
        x = nn.max_pool(
            x,
            window_shape=(2, 2, 2),
            strides=(2, 2, 2),
            padding="VALID"
        )
        # logsumexp over channel axis (which is now -1)
        x = jax.scipy.special.logsumexp(x, axis=-1, keepdims=True)
        x = nn.relu(x)
        # Output: (batch, D', H', W', 1) -> (batch, 1, D', H', W')
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 4
in_channels = 32
out_channels = 64
depth, height, width = 32, 128, 128
kernel_size = 3
stride = 1
padding = 1

def get_inputs():
    # Return a list with a single input array of shape (batch, in_channels, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]