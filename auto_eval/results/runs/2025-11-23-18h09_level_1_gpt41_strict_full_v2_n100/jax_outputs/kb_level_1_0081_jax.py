import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a depthwise 2D convolution with a square input and an asymmetric kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        kernel_size (int): Size of the convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax Conv expects (batch, height, width, channels) by default, so we need to transpose
        # Input x is (batch, channels, height, width)
        x = jnp.transpose(x, (0, 2, 3, 1))  # (batch, height, width, channels)
        conv = nn.Conv(
            features=self.in_channels,
            kernel_size=(self.kernel_size, 1),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (0, 0)],
            dilation=(self.dilation, 1),
            feature_group_count=self.in_channels,
            use_bias=self.bias,
            name="conv2d"
        )
        y = conv(x)
        y = jnp.transpose(y, (0, 3, 1, 2))  # Back to (batch, channels, height, width)
        return y

# Test code
batch_size = 64
in_channels = 8
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0
dilation = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding, dilation]