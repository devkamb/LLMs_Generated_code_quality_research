import jax
import jax.numpy as jnp
from jax import vmap

class Model:
    """
    Simple model that performs 2D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies 2D Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            jnp.ndarray: Output tensor with Average Pooling applied.
        """
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
        
        # Calculate output dimensions
        batch_size, channels, height, width = x.shape
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Create an output tensor
        output = jnp.zeros((batch_size, channels, out_height, out_width))

        # Perform average pooling
        for i in range(out_height):
            for j in range(out_width):
                h_start = i * self.stride
                w_start = j * self.stride
                output[:, :, i, j] = jnp.mean(
                    x_padded[:, :, h_start:h_start + self.kernel_size, w_start:w_start + self.kernel_size],
                    axis=(-2, -1)
                )

        return output

batch_size = 16
channels = 64
height = 2048
width = 2048
kernel_size = 11

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size]