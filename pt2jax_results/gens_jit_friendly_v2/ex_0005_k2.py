import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.depthwise_conv2d(x)

    def depthwise_conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, _, height_in, width_in = x.shape
        height_out = (height_in + 2 * self.padding - self.kernel_size) // self.stride + 1
        width_out = (width_in + 2 * self.padding - self.kernel_size) // self.stride + 1

        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))

        # Depthwise convolution
        y = jnp.zeros((batch_size, self.out_channels, height_out, width_out))
        for i in range(self.out_channels):
            for j in range(self.in_channels):
                y = y.at[:, i, :, :].set(
                    y[:, i, :, :] + self.conv2d_single_channel(x_padded[:, j, :, :], i)
                )
        if self.bias:
            y += self.get_bias().reshape(1, self.out_channels, 1, 1)
        return y

    def conv2d_single_channel(self, x: jnp.ndarray, channel: int) -> jnp.ndarray:
        kernel = jnp.ones((self.kernel_size, self.kernel_size))  # Example kernel
        return jax.lax.conv_general_dilated(
            x[jnp.newaxis, channel, :, :], 
            kernel[jnp.newaxis, jnp.newaxis, :, :], 
            window_strides=(self.stride, self.stride), 
            padding='VALID'
        )[0]

    def get_bias(self) -> jnp.ndarray:
        return jnp.zeros(self.out_channels) if self.bias else None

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