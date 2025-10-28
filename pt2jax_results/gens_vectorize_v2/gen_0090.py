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

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (0, 0)), mode='constant')
        height_out = (x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        width_out = x.shape[3]

        kernel_shape = (self.kernel_size, 1)
        conv_out = jax.lax.conv_general_dilated(
            x_padded,
            jnp.ones((self.kernel_size, 1, self.in_channels)),
            window_strides=(self.stride, 1),
            padding='VALID',
            dilation=(self.dilation, 1),
            feature_group_count=self.in_channels
        )

        return conv_out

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