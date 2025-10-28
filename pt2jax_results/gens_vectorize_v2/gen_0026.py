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
        batch_size, _, length = x.shape
        length_out = (length - 1) * self.stride - 2 * self.padding + self.dilation * (self.kernel_size - 1) + 1
        output = jnp.zeros((batch_size, self.out_channels, length_out))

        for i in range(self.kernel_size):
            start = i * self.dilation - self.padding
            end = start + length
            output += jnp.where((jnp.arange(length_out) % self.stride) == 0, x[:, :, start:end], 0)

        if self.bias:
            output += self.bias

        return output

# Test code
batch_size = 16
in_channels = 32
out_channels = 64
kernel_size = 3
# long sequence
length = 131072
stride = 2
padding = 1
dilation = 2

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, dilation]