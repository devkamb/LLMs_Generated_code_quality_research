import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a convolution, applies HardSwish, and then ReLU.
    """
    in_channels: int
    out_channels: int
    kernel_size: int

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=True,
        )(x)
        # HardSwish: x * relu6(x + 3) / 6
        x = x * jnp.clip(x + 3, 0, 6) / 6
        x = jnp.maximum(x, 0)
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128
kernel_size = 3

def get_inputs():
    # Flax expects NHWC by default, but we keep NCHW for parity with PyTorch
    # So we will use data_format='NCHW' in Conv if needed, but Flax Conv expects NHWC
    # Let's transpose input to NHWC for Flax
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height, width),
        minval=0.0,
        maxval=1.0
    )
    # Transpose to NHWC for Flax Conv
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]