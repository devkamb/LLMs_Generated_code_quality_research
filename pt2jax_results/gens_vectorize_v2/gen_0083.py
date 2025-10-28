import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias
        self.out_channels = out_channels

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, in_channels, height_in, width_in = x.shape
        height_out = (height_in + 2 * self.padding - self.kernel_size) // self.stride + 1
        width_out = (width_in + 2 * self.padding - self.kernel_size) // self.stride + 1

        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))

        def depthwise_conv(channel):
            return jax.lax.conv_general_dilated(
                channel[None, ...],
                jnp.ones((self.kernel_size, self.kernel_size)),
                window_strides=(self.stride, self.stride),
                padding='VALID'
            )[0]

        output = jax.vmap(depthwise_conv)(x_padded)
        if self.bias:
            output += jnp.zeros((batch_size, self.out_channels, height_out, width_out))  # Add bias if needed
        return output

# Test code
batch_size = 64
in_channels = 128
out_channels = 128
kernel_size = 3
width_in = 512
height_in = 256
stride = 1
padding = 0

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding]