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

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._conv_transpose(x)

    def _conv_transpose(self, x: jnp.ndarray) -> jnp.ndarray:
        # Calculate output length
        batch_size, _, length = x.shape
        length_out = (length - 1) * self.stride - 2 * self.padding + self.dilation * (self.kernel_size - 1) + 1

        # Initialize output tensor
        output = jnp.zeros((batch_size, self.out_channels, length_out))

        # Perform transposed convolution
        for i in range(length):
            start = i * self.stride
            end = start + self.kernel_size * self.dilation
            output = output.at[:, :, start:end:self.dilation].add(x[:, :, i:i + 1])

        if self.bias:
            output += self.bias_vector()

        return output

    def bias_vector(self):
        return jnp.zeros((1, self.out_channels, 1))

# Test code
batch_size = 32
in_channels = 32
out_channels = 64
kernel_size = 5
length = 131072
stride = 1
padding = 0
dilation = 3

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]