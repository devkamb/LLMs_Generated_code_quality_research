import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._conv_transpose2d(x)

    def _conv_transpose2d(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.conv_transpose(
            x,
            self.out_channels,
            self.kernel_size,
            strides=self.stride,
            padding=self.padding,
            output_padding=self.output_padding,
            dilation=self.dilation,
            feature_group_count=self.groups,
            use_bias=self.bias
        )

# Test code
batch_size = 64
in_channels = 64
out_channels = 128
kernel_size = (3, 5)
height_in = 128
width_in = 256

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization