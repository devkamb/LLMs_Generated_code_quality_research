import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Performs a depthwise-separable 2D convolution operation.

    Args:
        in_channels (int): Number of channels in the input tensor.
        out_channels (int): Number of channels produced by the convolution.
        kernel_size (int): Size of the convolution kernel.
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
        # Depthwise convolution
        depthwise = nn.Conv(
            features=self.in_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            padding=[(self.padding, self.padding), (self.padding, self.padding)],
            dilation=(self.dilation, self.dilation),
            feature_group_count=self.in_channels,
            use_bias=self.bias,
            name="depthwise"
        )
        # Pointwise convolution
        pointwise = nn.Conv(
            features=self.out_channels,
            kernel_size=(1, 1),
            strides=(1, 1),
            padding='VALID',
            use_bias=self.bias,
            name="pointwise"
        )
        x = depthwise(x)
        x = pointwise(x)
        return x

# Test code
batch_size = 16
in_channels = 64
out_channels = 128
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 1
dilation = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, height, width, in_channels))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]

# Example usage
if __name__ == "__main__":
    # Flax expects NHWC, so we generate input accordingly
    x = get_inputs()[0]
    model = Model(*get_init_inputs())
    variables = model.init(jax.random.PRNGKey(42), x)
    y = model.apply(variables, x)
    print("Output shape:", y.shape)