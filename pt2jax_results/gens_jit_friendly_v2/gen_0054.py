import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv2d(x)

    def conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.conv_general_dilated(
            x,
            self.kernel_size,
            strides=(self.stride, self.stride),
            padding=((self.padding[0], self.padding[0]), (self.padding[1], self.padding[1])),
            dilation=self.dilation,
            feature_group_count=self.in_channels,
            channel_axis=1,
            kernel_shape=(self.out_channels, self.in_channels) + self.kernel_size
        )

# Test code
batch_size = 8
in_channels = 32
out_channels = 64
kernel_size = (5, 9)
width = 512
height = 512
stride = 1
padding = (2, 4)
dilation = (2, 3)

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]