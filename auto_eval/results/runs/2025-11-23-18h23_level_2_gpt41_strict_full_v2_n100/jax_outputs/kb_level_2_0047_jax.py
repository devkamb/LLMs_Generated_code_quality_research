import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, applies activation, and then applies Batch Normalization.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    eps: float = 1e-5
    momentum: float = 0.1

    @nn.compact
    def __call__(self, x, train=True):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=True
        )(x)
        # Activation: multiply(tanh(softplus(x)), x)
        x = jnp.tanh(nn.softplus(x)) * x
        x = nn.BatchNorm(
            use_running_average=not train,
            momentum=self.momentum,
            epsilon=self.eps
        )(x)
        return x

batch_size = 64
in_channels = 64
out_channels = 128
height, width = 128, 128
kernel_size = 3

def get_inputs():
    # Flax expects NHWC by default, but Conv2d in PyTorch uses NCHW.
    # We'll use NCHW for input, and set Conv to use channels_first.
    # But Flax's Conv expects NHWC, so we need to transpose.
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height, width),
        dtype=jnp.float32
    )
    # Transpose to NHWC for Flax
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]