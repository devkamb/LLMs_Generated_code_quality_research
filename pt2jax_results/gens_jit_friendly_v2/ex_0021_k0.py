import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.depthwise_conv2d(x)

    def depthwise_conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        return jax.lax.conv_general_dilated(
            x,
            jnp.ones((self.kernel_size, self.kernel_size, 1, 1)),  # Depthwise kernel
            window_strides=(self.stride, self.stride),
            padding=((self.padding, self.padding), (self.padding, self.padding)),
            feature_group_count=self.in_channels,
            precision=jax.lax.Precision.HIGHEST
        )

# Test code
batch_size = 16
in_channels = 64
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding]