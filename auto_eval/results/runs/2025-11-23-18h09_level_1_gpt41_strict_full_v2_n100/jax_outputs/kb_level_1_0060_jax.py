import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a transposed 1D convolution operation.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel.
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
        # Flax ConvTranspose uses (batch, length, channels), so we need to transpose
        # PyTorch: (batch, channels, length)
        # Flax:    (batch, length, channels)
        x = jnp.swapaxes(x, 1, 2)
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size,),
            strides=(self.stride,),
            padding=[(self.padding, self.padding)],
            use_bias=self.bias,
            feature_group_count=self.groups,
            # output_padding is not directly supported in Flax, but we can handle it below
        )
        y = conv(x)
        # Handle output_padding if needed
        if self.output_padding > 0:
            # Pad one side of the output along the length dimension
            pad_width = [(0, 0), (0, self.output_padding), (0, 0)]
            y = jnp.pad(y, pad_width, mode='constant')
        # Transpose back to (batch, channels, length)
        y = jnp.swapaxes(y, 1, 2)
        return y

# Test code
batch_size = 64
in_channels = 128
out_channels = 128
kernel_size = 3
length = 65536

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]