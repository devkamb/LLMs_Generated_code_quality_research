import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a convolution, applies Batch Normalization, and scales the output.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    scaling_factor: float

    @nn.compact
    def __call__(self, x, *, train=True):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=True,
            padding='SAME'
        )(x)
        x = nn.BatchNorm(use_running_average=not train, axis=1)(x)
        x = x * self.scaling_factor
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128
kernel_size = 3
scaling_factor = 2.0

def get_inputs():
    # Flax expects NCHW by default for Conv/BatchNorm if axis=1
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scaling_factor]