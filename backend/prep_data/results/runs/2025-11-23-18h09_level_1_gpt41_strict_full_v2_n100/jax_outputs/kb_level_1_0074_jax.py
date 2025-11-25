import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a 3D transposed convolution operation with square input and square kernel,
    and supports padding, dilation, and stride.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel (square kernel, so only one value needed).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int, optional): Padding applied to the input. Defaults to 0.
        dilation (int, optional): Spacing between kernel elements. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax expects input shape (batch, D, H, W, C)
        # PyTorch uses (batch, C, D, H, W)
        # So we need to transpose before and after
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (N, D, H, W, C)
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)] * 3,
            kernel_dilation=(self.dilation, self.dilation, self.dilation),
            use_bias=self.bias,
            feature_group_count=1,
            dtype=x.dtype,
        )
        y = conv(x)
        y = jnp.transpose(y, (0, 4, 1, 2, 3))  # (N, C, D, H, W)
        return y

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_size = 3
depth = 16
height = 32
width = 32
stride = 2
padding = 1
dilation = 2

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, in_channels, depth, height, width),
        dtype=jnp.float32
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]