import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Tuple, Callable, Optional

class Model(nn.Module):
    """
    Performs a transposed 3D convolution operation with asymmetric input and a square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel.
        stride (int or tuple, optional): Stride of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
        output_padding (int or tuple, optional): Additional size added to one side of each dimension in the output shape. 
        dilation (int or tuple, optional): Spacing between kernel elements. Defaults to 1.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    output_padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax expects (N, D, H, W, C), PyTorch uses (N, C, D, H, W)
        # Transpose to (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        # Flax ConvTranspose expects kernel shape (D, H, W, out_chan, in_chan)
        ConvT = nn.ConvTranspose
        y = ConvT(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride) if isinstance(self.stride, int) else tuple(self.stride),
            padding=[(self.padding, self.padding)]*3 if isinstance(self.padding, int) else self.padding,
            kernel_dilation=(self.dilation, self.dilation, self.dilation) if isinstance(self.dilation, int) else tuple(self.dilation),
            feature_group_count=self.groups,
            use_bias=self.bias,
            transpose_kernel=True,  # For ConvTranspose3D
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )(x)
        # If output_padding is set, pad the output accordingly
        if self.output_padding != 0:
            if isinstance(self.output_padding, int):
                pad = [(0,0), (0,self.output_padding), (0,self.output_padding), (0,self.output_padding), (0,0)]
            else:
                pad = [(0,0)]
                for p in self.output_padding:
                    pad.append((0,p))
                pad.append((0,0))
            y = jnp.pad(y, pad)
        # Transpose back to (N, C, D, H, W)
        y = jnp.transpose(y, (0, 4, 1, 2, 3))
        return y

# Test code
batch_size = 8
in_channels = 48
out_channels = 24
kernel_size = 3
depth = 96
height = 96
width = 96

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization