import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    This model performs a convolution, average pooling, applies sigmoid, and sums the result.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    pool_kernel_size: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = nn.avg_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size),
            padding='VALID'
        )
        x = jax.nn.sigmoid(x)
        x = jnp.sum(x, axis=(1, 2, 3))  # Sum over all spatial dimensions
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 384, 384
kernel_size = 3
pool_kernel_size = 4

def get_inputs():
    # Flax expects NHWC by default, but Conv2d in PyTorch uses NCHW.
    # We'll keep NCHW for compatibility, and set data_format='NCHW' in Conv if needed.
    # But Flax's nn.Conv expects NHWC, so we need to transpose.
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height, width),
        minval=0.0,
        maxval=1.0
    )
    # Transpose to NHWC for Flax
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, pool_kernel_size]