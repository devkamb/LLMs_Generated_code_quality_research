import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a standard 3D convolution operation with an asymmetric input and a square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel (kernel_size x kernel_size).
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
        # Flax Conv generalizes to N-dim, but for 3D, use nn.Conv with dimension_numbers
        # PyTorch input: (N, C, H, W, D)
        # Flax expects: (N, H, W, D, C) by default, but we can specify dimension_numbers
        # We'll keep input as (N, C, H, W, D) and set dimension_numbers accordingly

        # kernel_shape: (kernel_size, kernel_size, 1)
        kernel_shape = (self.kernel_size, self.kernel_size, 1)
        strides = (self.stride, self.stride, 1)
        dilations = (self.dilation, self.dilation, 1)

        # Padding: PyTorch's 'padding' is int, applies to all spatial dims
        # Flax expects 'padding' as a string or a tuple of (before, after) for each dim
        # We'll convert int padding to tuple for each spatial dim
        if isinstance(self.padding, int):
            pad = [(self.padding, self.padding)] * 3
        else:
            pad = self.padding

        # Flax Conv expects input in (N, spatial_dims..., C) by default, but we can set dimension_numbers
        # We'll use (N, C, H, W, D) for input, (O, I, KH, KW, KD) for kernel, and (N, C, H, W, D) for output
        # So, set dimension_numbers accordingly
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=kernel_shape,
            strides=strides,
            padding=pad,
            kernel_dilation=dilations,
            feature_group_count=self.groups,
            use_bias=self.bias,
            dimension_numbers=('NCHWD', 'OIHWD', 'NCHWD'),
        )
        return conv(x)

# Test code
batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
width = 256
height = 256
depth = 10

def get_inputs():
    # Return a list with a single JAX array of shape (batch_size, in_channels, height, width, depth)
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width, depth))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization