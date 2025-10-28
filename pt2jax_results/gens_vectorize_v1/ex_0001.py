import jax
import jax.numpy as jnp
from jax import vmap

class Model:
    """
    Simple model that performs 3D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, depth, height, width).

        Returns:
            jnp.ndarray: Output tensor with Average Pooling applied, shape depends on kernel_size, stride and padding.
        """
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')

        # Calculate output dimensions
        batch_size, channels, depth, height, width = x.shape
        out_depth = (depth + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_height = (height + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_width = (width + 2 * self.padding - self.kernel_size) // self.stride + 1

        # Create output tensor
        output = jnp.zeros((batch_size, channels, out_depth, out_height, out_width))

        # Perform average pooling
        for d in range(out_depth):
            for h in range(out_height):
                for w in range(out_width):
                    d_start = d * self.stride
                    h_start = h * self.stride
                    w_start = w * self.stride
                    output[:, :, d, h, w] = jnp.mean(
                        x_padded[:, :, d_start:d_start + self.kernel_size, h_start:h_start + self.kernel_size, w_start:w_start + self.kernel_size],
                        axis=(2, 3, 4)
                    )

        return output

batch_size = 16
channels = 32
depth = 128
height = 128
width = 256
kernel_size = 3
stride = 2
padding = 1

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]