import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a transposed 3D convolution with a square input and an asymmetric kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (kernel_depth, kernel_width, kernel_height), 
                             where kernel_width == kernel_height.
        stride (tuple, optional): Stride of the convolution. Defaults to (1, 1, 1).
        padding (tuple, optional): Padding applied to the input. Defaults to (0, 0, 0).
        output_padding (tuple, optional): Additional size added to one side of the output shape. Defaults to (0, 0, 0).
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
        # Flax ConvTranspose uses (batch, spatial..., features)
        # PyTorch uses (batch, channels, D, W, H)
        # We'll transpose to (batch, D, W, H, channels), apply ConvTranspose, then transpose back

        # Move channels to last axis
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (B, D, W, H, C)

        # Flax ConvTranspose expects kernel_shape as (D, W, H)
        # Flax ConvTranspose3D expects features=out_channels, kernel_size, strides, padding, use_bias
        # Flax does not support output_padding directly; we handle it after convolution if needed

        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            use_bias=self.bias,
            feature_group_count=self.groups,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        y = conv(x)

        # Handle output_padding if needed
        if any(p > 0 for p in self.output_padding):
            # y shape: (B, D, W, H, C)
            pad_d, pad_w, pad_h = self.output_padding
            pad_widths = [
                (0, 0),  # batch
                (0, pad_d),
                (0, pad_w),
                (0, pad_h),
                (0, 0),  # channels
            ]
            y = jnp.pad(y, pad_widths, mode='constant')

        # Move channels back to second axis
        y = jnp.transpose(y, (0, 4, 1, 2, 3))  # (B, C, D, W, H)
        return y

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_depth = 3
kernel_width = 5
kernel_height = 5
depth = 64
width = 64
height = 64

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, depth, width, height),
        dtype=jnp.float32
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, (kernel_depth, kernel_width, kernel_height)]