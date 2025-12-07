import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a 2D transposed convolution operation with asymmetric input and square kernel, supporting dilation, padding, and stride.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel (square, e.g., 3 for a 3x3 kernel).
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
        # Flax ConvTranspose uses (batch, height, width, channels)
        # Input x is (batch, in_channels, height, width) -> need to transpose
        x = jnp.transpose(x, (0, 2, 3, 1))  # (N, H, W, C)
        conv = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            kernel_dilation=(self.dilation, self.dilation),
            use_bias=self.bias,
            feature_group_count=1,
            dtype=x.dtype,
        )
        y = conv(x)
        # Output is (batch, height_out, width_out, out_channels) -> transpose back
        y = jnp.transpose(y, (0, 3, 1, 2))
        return y

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_size = 3
height_in = 64
width_in = 128
stride = 5
padding = 1
dilation = 2

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]

# Example usage:
if __name__ == "__main__":
    # Initialize model
    model = Model(*get_init_inputs())
    # Get input
    x, = get_inputs()
    # Initialize parameters
    variables = model.init(jax.random.PRNGKey(42), x)
    # Forward pass
    y = model.apply(variables, x)
    print("Input shape:", x.shape)
    print("Output shape:", y.shape)