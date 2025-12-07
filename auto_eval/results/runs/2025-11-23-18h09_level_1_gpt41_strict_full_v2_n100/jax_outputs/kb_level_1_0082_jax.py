import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a depthwise 2D convolution with asymmetric input and square kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the square convolution kernel.
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax nn.Conv expects NHWC, so we need to transpose
        # PyTorch: (N, C, H, W) -> Flax: (N, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            feature_group_count=self.in_channels,
            use_bias=self.bias,
            name="depthwise_conv"
        )
        y = conv(x)
        # Transpose back to (N, C, H, W)
        y = jnp.transpose(y, (0, 3, 1, 2))
        return y

# Test code
batch_size = 64
in_channels = 128
out_channels = 128
kernel_size = 3
width_in = 512
height_in = 256
stride = 1
padding = 0

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, height_in, width_in),
        dtype=jnp.float32
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]