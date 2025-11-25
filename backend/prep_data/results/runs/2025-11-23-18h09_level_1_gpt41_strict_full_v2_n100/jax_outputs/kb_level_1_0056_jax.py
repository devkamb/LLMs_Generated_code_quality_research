import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a standard 3D convolution operation with a square input and an asymmetric kernel.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (tuple): Size of the convolution kernel (kernel_width, kernel_height, kernel_depth).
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
        # Flax nn.Conv expects (batch, spatial..., channels)
        # PyTorch input: (batch, in_channels, width, height, depth)
        # JAX/Flax expects: (batch, width, height, depth, in_channels)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))  # (B, W, H, D, C)
        conv = nn.Conv(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=(self.stride,)*3 if isinstance(self.stride, int) else self.stride,
            padding=self._get_padding(),
            kernel_dilation=(self.dilation,)*3 if isinstance(self.dilation, int) else self.dilation,
            feature_group_count=self.groups,
            use_bias=self.bias,
        )
        y = conv(x)
        # Output: (batch, width_out, height_out, depth_out, out_channels)
        # Transpose back to (batch, out_channels, width_out, height_out, depth_out)
        y = jnp.transpose(y, (0, 4, 1, 2, 3))
        return y

    def _get_padding(self):
        # Flax nn.Conv accepts 'SAME', 'VALID', or a tuple of (before, after) for each spatial dim
        # PyTorch's padding can be int or tuple
        if self.padding == 0:
            return 'VALID'
        elif self.padding == 'same' or self.padding == 'SAME':
            return 'SAME'
        elif isinstance(self.padding, int):
            # Symmetric padding for all dims
            return [(self.padding, self.padding)] * 3
        elif isinstance(self.padding, tuple):
            # PyTorch: (pad_w, pad_h, pad_d)
            # Flax expects [(before, after), ...] for each dim
            return [(p, p) for p in self.padding]
        else:
            raise ValueError(f"Unsupported padding: {self.padding}")

# Test code
batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5, 7)  # Asymmetric kernel
width = 64
height = 64
depth = 64

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, width, height, depth))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(*get_init_inputs())
    x = get_inputs()[0]
    variables = model.init(jax.random.PRNGKey(42), x)
    y = model.apply(variables, x)
    print("Output shape:", y.shape)
    # Should be (batch_size, out_channels, width_out, height_out, depth_out)