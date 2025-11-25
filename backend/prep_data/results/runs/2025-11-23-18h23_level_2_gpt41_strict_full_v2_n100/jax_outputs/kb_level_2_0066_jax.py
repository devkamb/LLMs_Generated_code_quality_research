import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies Softmax, and performs two max pooling operations.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    pool_kernel_size: int

    @nn.compact
    def __call__(self, x):
        # Conv3D in Flax expects (N, D, H, W, C), so we need to transpose
        # Input: (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True,
        )(x)
        # Softmax along channel axis (last axis after transpose)
        x = nn.softmax(x, axis=-1)
        # MaxPool3D: pool over (D, H, W)
        x = nn.max_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            padding='SAME'
        )
        x = nn.max_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size, self.pool_kernel_size),
            padding='SAME'
        )
        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
pool_kernel_size = 2

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, depth, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, pool_kernel_size]