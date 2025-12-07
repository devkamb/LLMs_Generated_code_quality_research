import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a 3D transposed convolution operation with asymmetric input and kernel, and optional stride.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple of ints): Size of the convolution kernel in the form (kernel_size_depth, kernel_size_height, kernel_size_width).
        stride (tuple of ints, optional): Stride of the convolution in the form (stride_depth, stride_height, stride_width). Defaults to (1, 1, 1).
        padding (tuple of ints, optional): Padding applied to the input in the form (padding_depth, padding_height, padding_width). Defaults to (0, 0, 0).
        output_padding (tuple of ints, optional): Additional size added to one side of the output shape. Defaults to (0, 0, 0).
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: tuple = (1, 1, 1)
    padding: tuple = (0, 0, 0)
    output_padding: tuple = (0, 0, 0)
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, D, H, W, C) by default, so we need to permute axes
        # Input: (batch, in_channels, D, H, W) -> (batch, D, H, W, in_channels)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=[(self.padding[0], self.padding[0]),
                     (self.padding[1], self.padding[1]),
                     (self.padding[2], self.padding[2])],
            feature_group_count=self.groups,
            use_bias=self.bias,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
            # Flax does not support output_padding directly; we handle it below
        )
        y = conv(x)
        # Handle output_padding manually if needed
        if any(p > 0 for p in self.output_padding):
            # y shape: (batch, D, H, W, out_channels)
            pad_d, pad_h, pad_w = self.output_padding
            pad_widths = [
                (0, 0),  # batch
                (0, pad_d),
                (0, pad_h),
                (0, pad_w),
                (0, 0),  # channels
            ]
            y = jnp.pad(y, pad_widths)
        # Output: (batch, D, H, W, out_channels) -> (batch, out_channels, D, H, W)
        y = jnp.transpose(y, (0, 4, 1, 2, 3))
        return y

# Test code
batch_size = 8
in_channels = 32
out_channels = 32
kernel_size = (3, 5, 7)
depth = 12
height = 24
width = 48
stride = (2, 2, 2)
padding = (1, 2, 3)
output_padding = (1, 1, 1)
groups = 4

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, groups]