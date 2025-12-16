import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a standard 2D convolution operation with a square input and square kernel.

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
        # Flax nn.Conv expects NHWC, so we need to transpose if input is NCHW
        # PyTorch: (N, C, H, W) -> Flax: (N, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=self._get_flax_padding(),
            kernel_dilation=(self.dilation, self.dilation),
            feature_group_count=self.groups,
            use_bias=self.bias,
        )
        y = conv(x)
        # Transpose back to NCHW
        y = jnp.transpose(y, (0, 3, 1, 2))
        return y

    def _get_flax_padding(self):
        # PyTorch's 'padding' is an int: number of zeros on each side
        # Flax accepts 'SAME', 'VALID', or a tuple of pad sizes
        if self.padding == 0:
            return 'VALID'
        else:
            # Flax expects ((pad_top, pad_bottom), (pad_left, pad_right))
            return ((self.padding, self.padding), (self.padding, self.padding))

# Test code
batch_size = 16
in_channels = 16
out_channels = 128
kernel_size = 3
width = 1024
height = 1024

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization