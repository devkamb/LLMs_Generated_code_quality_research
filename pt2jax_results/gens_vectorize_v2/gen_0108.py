import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.bias = bias

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        return self._depthwise_conv2d(x)

    def _depthwise_conv2d(self, x: jnp.ndarray) -> jnp.ndarray:
        batch_size, _, height, width = x.shape
        padded_x = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        
        height_out = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        width_out = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Create kernel indices
        kernel_indices = jnp.arange(self.kernel_size)
        row_indices = jnp.repeat(kernel_indices[:, None], self.kernel_size, axis=1)
        col_indices = jnp.repeat(kernel_indices[None, :], self.kernel_size, axis=0)

        # Compute output
        output = jnp.zeros((batch_size, self.in_channels, height_out, width_out))
        for i in range(height_out):
            for j in range(width_out):
                h_start = i * self.stride
                w_start = j * self.stride
                output[:, :, i, j] = jnp.sum(
                    padded_x[:, :, h_start:h_start + self.kernel_size, w_start:w_start + self.kernel_size] *
                    jnp.ones((self.in_channels, self.kernel_size, self.kernel_size)),
                    axis=(2, 3)
                )

        if self.bias:
            output += self.bias

        return output

# Test code
batch_size = 16
in_channels = 64
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding]