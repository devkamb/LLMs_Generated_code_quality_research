import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a depthwise 2D convolution operation with square input and square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        kernel_size (int): Size of the convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax nn.Conv: features, kernel_size, strides, padding, feature_group_count, use_bias
        conv = nn.Conv(
            features=self.in_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            feature_group_count=self.in_channels,
            use_bias=self.bias,
        )
        return conv(x)

# Test code
batch_size = 16
in_channels = 64
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height, width)
    )
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding]