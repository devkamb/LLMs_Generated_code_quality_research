import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a pointwise 2D convolution operation.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=self.bias,
            name='conv1d'
        )
        return conv(x)

# Test code
batch_size = 16
in_channels = 64
out_channels = 128
width = 1024
height = 1024

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height, width)
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels]