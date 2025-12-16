import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a transposed 2D convolution with asymmetric input and a square kernel.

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
        # Flax ConvTranspose uses NHWC, so we need to transpose
        # PyTorch: (N, C, H, W) -> Flax: (N, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            use_bias=self.bias,
            feature_group_count=self.groups,
            kernel_dilation=(1, 1),
        )
        y = conv(x)
        # Flax ConvTranspose does not have output_padding, so we manually pad if needed
        if self.output_padding > 0:
            pad_h = (0, self.output_padding)
            pad_w = (0, self.output_padding)
            y = jnp.pad(y, ((0,0), pad_h, pad_w, (0,0)))
        # Back to (N, C, H, W)
        y = jnp.transpose(y, (0, 3, 1, 2))
        return y

# Test code
batch_size = 8
in_channels = 32
out_channels = 32
kernel_size = 3
height_in = 512
width_in = 1024

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]