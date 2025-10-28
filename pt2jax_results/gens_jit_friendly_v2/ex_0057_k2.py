import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._conv_transpose(x)

    def _conv_transpose(self, x: jnp.ndarray) -> jnp.ndarray:
        # Calculate output length
        batch_size, _, length = x.shape
        length_out = (length - 1) * self.stride - 2 * self.padding + self.kernel_size + self.output_padding

        # Initialize output tensor
        output_shape = (batch_size, self.out_channels, length_out)
        output = jnp.zeros(output_shape)

        # Perform transposed convolution
        for i in range(self.kernel_size):
            output = output.at[:, :, i::self.stride].add(x[:, :, :length - i])

        if self.bias:
            output += jnp.zeros((batch_size, self.out_channels, 1))  # Add bias if needed

        return output

# Test code
batch_size = 64
in_channels = 128
out_channels = 128
kernel_size = 3
# much larger signal length for heavier workload
length = 65536

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization