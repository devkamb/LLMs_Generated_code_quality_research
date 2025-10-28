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
        # Extract parameters
        batch_size, _, height, width = x.shape
        kernel_height, kernel_width = self.kernel_size
        pad_top, pad_bottom, pad_left, pad_right = self.padding[0], self.padding[0], self.padding[1], self.padding[1]
        dilated_kernel_height = kernel_height + (kernel_height - 1) * (self.dilation[0] - 1)
        dilated_kernel_width = kernel_width + (kernel_width - 1) * (self.dilation[1] - 1)

        # Calculate output dimensions
        height_out = (height + pad_top + pad_bottom - dilated_kernel_height) // self.stride + 1
        width_out = (width + pad_left + pad_right - dilated_kernel_width) // self.stride + 1

        # Initialize output
        output = jnp.zeros((batch_size, self.out_channels, height_out, width_out))

        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (pad_top, pad_bottom), (pad_left, pad_right)), mode='constant')

        # Perform convolution
        for i in range(height_out):
            for j in range(width_out):
                h_start = i * self.stride
                h_end = h_start + dilated_kernel_height
                w_start = j * self.stride
                w_end = w_start + dilated_kernel_width

                region = x_padded[:, :, h_start:h_end:self.dilation[0], w_start:w_end:self.dilation[1]]
                output[:, :, i, j] = jnp.sum(region, axis=(1, 2, 3))

                if self.bias:
                    output[:, :, i, j] += self.bias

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