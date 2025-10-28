import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, _, length = x.shape
        padded_x = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode='constant')
        length_out = (length + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        
        # Create output tensor
        output = jnp.zeros((batch_size, self.out_channels, length_out))

        for i in range(self.kernel_size):
            start = i * self.dilation
            end = start + length_out * self.stride
            output += padded_x[:, :, start:end:self.stride] * self.kernel[:, :, i]

        if self.bias:
            output += self.bias_vector[:, None]

        return output

# Test code
batch_size = 32
in_channels = 64
out_channels = 128
kernel_size = 3
length = 131072

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization