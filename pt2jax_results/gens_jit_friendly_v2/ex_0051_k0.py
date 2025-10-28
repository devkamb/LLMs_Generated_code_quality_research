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
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding[0], self.padding[0]), (self.padding[1], self.padding[1])), mode='constant')
        
        # Get dimensions
        batch_size, in_channels, height, width = x.shape
        kernel_height, kernel_width = self.kernel_size
        dilation_height, dilation_width = self.dilation

        # Calculate output dimensions
        height_out = (height + 2 * self.padding[0] - dilation_height * (kernel_height - 1) - 1) // self.stride + 1
        width_out = (width + 2 * self.padding[1] - dilation_width * (kernel_width - 1) - 1) // self.stride + 1

        # Initialize output
        output = jnp.zeros((batch_size, self.out_channels, height_out, width_out))

        # Perform convolution
        for i in range(height_out):
            for j in range(width_out):
                h_start = i * self.stride
                w_start = j * self.stride
                h_end = h_start + kernel_height * dilation_height
                w_end = w_start + kernel_width * dilation_width

                x_slice = x_padded[:, :, h_start:h_end:dilation_height, w_start:w_end:dilation_width]
                output = output.at[:, :, i, j].set(jnp.sum(x_slice, axis=(2, 3)))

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