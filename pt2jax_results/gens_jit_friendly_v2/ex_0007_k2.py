import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.dilation = dilation
        self.bias = bias

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        return self.conv1d(x)

    def conv1d(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, _, length = x.shape
        padding = (self.kernel_size - 1) * self.dilation
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (padding, 0)), mode='constant')
        
        length_out = (length + padding - (self.kernel_size - 1) * self.dilation) // self.stride + 1
        out = jnp.zeros((batch_size, self.out_channels, length_out))

        for i in range(length_out):
            start = i * self.stride
            end = start + self.kernel_size * self.dilation
            out = out.at[:, :, i].set(jnp.sum(x_padded[:, :, start:end:self.dilation] * jnp.ones((self.out_channels, self.kernel_size)), axis=2))

        if self.bias:
            out += jnp.zeros((batch_size, self.out_channels, 1))  # Placeholder for bias

        return out

# Test code
batch_size = 64
in_channels = 64
out_channels = 128
kernel_size = 3
# longer signal
length = 524280
stride = 3
dilation = 4

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, length))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, dilation]