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
        batch_size, in_channels, height, width = x.shape
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))

        # Calculate output dimensions
        height_out = (height + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        width_out = (width + 2 * self.padding - self.dilation * (1 - 1) - 1) // self.stride + 1

        # Prepare output tensor
        output = jnp.zeros((batch_size, in_channels, height_out, width_out))

        for i in range(height_out):
            for j in range(width_out):
                h_start = i * self.stride
                w_start = j * self.stride
                h_end = h_start + self.kernel_size * self.dilation
                w_end = w_start + 1  # Asymmetric kernel in width

                output = output.at[:, :, i, j].set(jnp.sum(x_padded[:, :, h_start:h_end:self.dilation, w_start:w_end], axis=(2, 3)))

        if self.bias:
            output += self.bias

        return output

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