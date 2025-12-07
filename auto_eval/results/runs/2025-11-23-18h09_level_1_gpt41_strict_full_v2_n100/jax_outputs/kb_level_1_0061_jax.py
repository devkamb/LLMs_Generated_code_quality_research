import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a transposed 2D convolution with a square input and an asymmetric kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (height, width).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
        output_padding (int or tuple, optional): Additional size added to one side of the output shape. Defaults to 0.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: int = 1
    padding: int = 0
    output_padding: int = 0
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels)
        # PyTorch uses (batch, channels, height, width)
        # So we need to transpose before and after
        x = jnp.transpose(x, (0, 2, 3, 1))  # BCHW -> BHWC

        # Flax ConvTranspose expects kernel_shape as (height, width)
        # groups: Flax ConvTranspose supports groups
        ConvT = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=(self.stride, self.stride) if isinstance(self.stride, int) else self.stride,
            padding=self._convert_padding(self.padding),
            use_bias=self.bias,
            feature_group_count=self.groups,
            kernel_init=nn.initializers.lecun_normal(),
            bias_init=nn.initializers.zeros,
        )

        y = ConvT(x)

        # Handle output_padding if needed
        if self.output_padding != 0:
            # output_padding can be int or tuple
            if isinstance(self.output_padding, int):
                output_padding = (self.output_padding, self.output_padding)
            else:
                output_padding = self.output_padding
            # Pad the output tensor on the right/bottom sides
            pad_h = (0, output_padding[0])
            pad_w = (0, output_padding[1])
            pad = ((0, 0), pad_h, pad_w, (0, 0))
            y = jnp.pad(y, pad, mode='constant')

        y = jnp.transpose(y, (0, 3, 1, 2))  # BHWC -> BCHW
        return y

    def _convert_padding(self, padding):
        # Flax ConvTranspose accepts 'SAME', 'VALID', or explicit pad tuples
        if isinstance(padding, int):
            if padding == 0:
                return 'VALID'
            else:
                return [(padding, padding), (padding, padding)]
        elif isinstance(padding, tuple):
            if padding == (0, 0):
                return 'VALID'
            else:
                return [(padding[0], padding[0]), (padding[1], padding[1])]
        else:
            return padding

# Test code
batch_size = 8
in_channels = 64
out_channels = 64
kernel_size = (3, 7)  # larger asymmetric kernel
width = 512
height = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]