import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Tuple, Any

class Model(nn.Module):
    """
    Performs a transposed 2D convolution operation with asymmetric input and kernel size.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Tuple of integers representing the kernel size (height, width).
        stride (tuple, optional): Tuple of integers representing the stride of the convolution. Defaults to (1, 1).
        padding (tuple, optional): Tuple of integers representing the padding applied to the input. Defaults to (0, 0).
        output_padding (tuple, optional): Tuple of integers representing the additional size added to one side of the output shape. Defaults to (0, 0).
        dilation (tuple, optional): Tuple of integers representing the spacing between kernel elements. Defaults to (1, 1).
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: Tuple[int, int]
    stride: Tuple[int, int] = (1, 1)
    padding: Tuple[int, int] = (0, 0)
    output_padding: Tuple[int, int] = (0, 0)
    dilation: Tuple[int, int] = (1, 1)
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        # Flax ConvTranspose uses NHWC, so we need to transpose if input is NCHW
        # PyTorch: (N, C, H, W) -> Flax: (N, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=self.stride,
            padding=self._flax_padding(),
            kernel_dilation=self.dilation,
            feature_group_count=self.groups,
            use_bias=self.bias,
            name="conv_transpose2d"
        )
        y = conv(x)
        # Flax ConvTranspose does not support output_padding directly.
        # If output_padding is nonzero, we manually pad the output.
        if self.output_padding != (0, 0):
            pad_h, pad_w = self.output_padding
            y = jnp.pad(y, ((0,0), (0,pad_h), (0,pad_w), (0,0)))
        # Back to NCHW
        y = jnp.transpose(y, (0, 3, 1, 2))
        return y

    def _flax_padding(self):
        # PyTorch's 'padding' is the number of zeros added to both sides of the input.
        # Flax expects 'SAME', 'VALID', or explicit ((before, after), (before, after))
        # We'll use explicit padding.
        pad_h, pad_w = self.padding
        return ((pad_h, pad_h), (pad_w, pad_w))

# Test code
batch_size = 64
in_channels = 64
out_channels = 128
kernel_size = (3, 5)
height_in = 128
width_in = 256

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(in_channels, out_channels, kernel_size)
    # Get input
    x = get_inputs()[0]
    # Initialize parameters
    variables = model.init(jax.random.PRNGKey(42), x)
    # Forward pass
    y = model.apply(variables, x)
    print("Output shape:", y.shape)