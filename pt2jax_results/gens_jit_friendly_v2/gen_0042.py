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

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv1d(x)

    def conv1d(self, x: jnp.ndarray) -> jnp.ndarray:
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode='constant')
        
        # Calculate output length
        length_out = (x.shape[2] + 2 * self.padding - self.dilation * (self.kernel_size - 1) - 1) // self.stride + 1
        
        # Initialize output tensor
        output = jnp.zeros((x.shape[0], self.out_channels, length_out))

        for i in range(length_out):
            start = i * self.stride
            end = start + self.kernel_size * self.dilation
            x_slice = x_padded[:, :, start:end:self.dilation]
            output = output.at[:, :, i].set(jnp.tensordot(x_slice, jnp.ones((self.kernel_size, self.out_channels)), axes=([1], [0])))

        if self.bias:
            output += jnp.zeros((1, self.out_channels, 1))  # Add bias if needed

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