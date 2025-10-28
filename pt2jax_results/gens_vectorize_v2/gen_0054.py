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

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._conv2d(x)

    def _conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, in_channels, height, width = x.shape
        kernel_height, kernel_width = self.kernel_size
        pad_top, pad_bottom = self.padding[0], self.padding[0]
        pad_left, pad_right = self.padding[1], self.padding[1]

        x_padded = jnp.pad(x, ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')

        out_height = (height + pad_top + pad_bottom - self.dilation[0] * (kernel_height - 1) - 1) // self.stride + 1
        out_width = (width + pad_left + pad_right - self.dilation[1] * (kernel_width - 1) - 1) // self.stride + 1

        output = jnp.zeros((batch_size, self.out_channels, out_height, out_width))

        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                w_start = j * self.stride
                h_end = h_start + kernel_height * self.dilation[0]
                w_end = w_start + kernel_width * self.dilation[1]

                output = output.at[:, :, i, j].set(jnp.sum(x_padded[:, :, h_start:h_end:self.dilation[0], w_start:w_end:self.dilation[1]], axis=(2, 3)))

        if self.bias:
            output += self.bias

        return output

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