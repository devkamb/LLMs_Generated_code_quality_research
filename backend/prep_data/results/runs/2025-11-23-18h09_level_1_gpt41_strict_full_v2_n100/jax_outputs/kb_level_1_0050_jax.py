import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a standard 2D convolution operation with an asymmetric input and a square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax nn.Conv expects (batch, height, width, channels)
        # PyTorch uses (batch, channels, height, width)
        # So we need to transpose before and after
        x = jnp.transpose(x, (0, 2, 3, 1))  # BCHW -> BHWC

        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self._get_flax_padding(),
            dilation=(self.dilation, self.dilation),
            feature_group_count=self.groups,
            use_bias=self.bias,
        )
        x = conv(x)
        x = jnp.transpose(x, (0, 3, 1, 2))  # BHWC -> BCHW
        return x

    def _get_flax_padding(self):
        # Flax nn.Conv accepts 'SAME', 'VALID', or explicit padding
        # PyTorch's padding is an integer: number of zeros on each side
        if self.padding == 0:
            return 'VALID'
        else:
            # Explicit padding: ((pad_top, pad_bottom), (pad_left, pad_right))
            return ((self.padding, self.padding), (self.padding, self.padding))

# Test code
batch_size = 8
height = 512
width = 1024
in_channels = 64
out_channels = 128
kernel_size = 3

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]