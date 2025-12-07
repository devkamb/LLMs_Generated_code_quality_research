import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a transposed 3D convolution with square input and square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        output_padding (int, optional): Additional size added to one side of the output shape. Defaults to 0.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    output_padding: int = 0
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, spatial..., features)
        # PyTorch uses (batch, channels, D, H, W)
        # So we need to transpose input and output accordingly
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            use_bias=self.bias,
            feature_group_count=self.groups,
            # Flax does not have output_padding, so we handle it below
        )
        y = conv(x)
        # Handle output_padding if needed
        if self.output_padding > 0:
            # Pad the output on the right side of each spatial dimension
            pad_width = [(0, 0)] + [(0, self.output_padding)] * 3 + [(0, 0)]
            y = jnp.pad(y, pad_width)
        # Transpose back to (N, C, D, H, W)
        y = jnp.transpose(y, (0, 4, 1, 2, 3))
        return y

# Test code
batch_size = 8
in_channels = 48
out_channels = 48
kernel_size = 3
depth = 64
height = 64
width = 64

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization