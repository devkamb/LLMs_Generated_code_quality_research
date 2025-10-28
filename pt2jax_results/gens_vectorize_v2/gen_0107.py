import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._conv_transpose2d(x)

    def _conv_transpose2d(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, in_channels, height_in, width_in = x.shape
        height_out = (height_in - 1) * self.stride - 2 * self.padding + self.dilation * (self.kernel_size - 1) + 1
        width_out = (width_in - 1) * self.stride - 2 * self.padding + self.dilation * (self.kernel_size - 1) + 1
        
        # Create output tensor
        output = jnp.zeros((batch_size, self.out_channels, height_out, width_out))

        # Perform transposed convolution
        for i in range(self.kernel_size):
            for j in range(self.kernel_size):
                output = output.at[:, :, i::self.stride, j::self.stride].add(
                    x[:, :, :height_out - self.dilation * (self.kernel_size - 1), :width_out - self.dilation * (self.kernel_size - 1)].reshape(batch_size, in_channels, -1)
                )

        if self.bias:
            output += self.bias

        return output

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_size = 3
height_in = 64
width_in = 128
stride = 5
padding = 1
dilation = 2

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height_in, width_in))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]