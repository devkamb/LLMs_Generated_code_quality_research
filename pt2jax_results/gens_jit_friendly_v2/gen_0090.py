import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.depthwise_conv2d(x)

    def depthwise_conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.nn.conv2d(
            x,
            jnp.ones((self.kernel_size, 1, self.in_channels)),  # Kernel weights
            strides=(self.stride, 1),
            padding=((self.padding, self.padding), (0, 0)),
            dilation=(self.dilation, 1),
            feature_group_count=self.in_channels,
            use_bias=self.bias
        )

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