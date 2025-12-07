import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a standard 2D convolution operation with a square input and an asymmetric kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (height, width).
        stride (int, optional): Stride of the convolution. Defaults to 1.
        padding (int or tuple, optional): Padding applied to the input. Defaults to 0.
        dilation (int or tuple, optional): Spacing between kernel elements. Defaults to 1.
        groups (int, optional): Number of blocked connections from input channels to output channels. Defaults to 1.
        bias (bool, optional): If `True`, adds a learnable bias to the output. Defaults to `False`.
    """
    in_channels: int
    out_channels: int
    kernel_size: tuple
    stride: int = 1
    padding: int = 0
    dilation: int = 1
    groups: int = 1
    bias: bool = False

    @nn.compact
    def __call__(self, x):
        # Flax nn.Conv expects kernel_size as (height, width)
        # Flax uses "channels_last" by default, but we set feature_group_count for groups
        # Flax's Conv expects input shape (batch, height, width, channels)
        # PyTorch uses (batch, channels, height, width)
        # So we need to transpose before and after
        x = jnp.transpose(x, (0, 2, 3, 1))  # BCHW -> BHWC

        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=(self.stride, self.stride) if isinstance(self.stride, int) else self.stride,
            padding=self._convert_padding(self.padding),
            dilation=(self.dilation, self.dilation) if isinstance(self.dilation, int) else self.dilation,
            feature_group_count=self.groups,
            use_bias=self.bias,
            name="conv2d"
        )
        y = conv(x)
        y = jnp.transpose(y, (0, 3, 1, 2))  # BHWC -> BCHW
        return y

    def _convert_padding(self, padding):
        # Flax nn.Conv accepts 'SAME', 'VALID', or ((pad_top, pad_bottom), (pad_left, pad_right))
        # PyTorch accepts int or tuple, which is symmetric
        if isinstance(padding, str):
            return padding.upper()
        if isinstance(padding, int):
            return ((padding, padding), (padding, padding))
        if isinstance(padding, tuple):
            if len(padding) == 2:
                return ((padding[0], padding[0]), (padding[1], padding[1]))
            elif len(padding) == 4:
                # (pad_left, pad_right, pad_top, pad_bottom)
                return ((padding[2], padding[3]), (padding[0], padding[1]))
        raise ValueError(f"Unsupported padding: {padding}")

# Test code
batch_size = 8
in_channels = 32
out_channels = 64
kernel_size = (5, 9)
width = 512
height = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(*get_init_inputs())
    # Create dummy input
    x = get_inputs()[0]
    # Initialize parameters
    variables = model.init(jax.random.PRNGKey(42), x)
    # Forward pass
    y = model.apply(variables, x)
    print("Output shape:", y.shape)