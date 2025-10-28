import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs 2D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        """
        Initializes the Average Pooling layer.

        Args:
            kernel_size (int): Size of the pooling window.
            stride (int, optional): Stride of the pooling operation. Defaults to None (same as kernel_size).
            padding (int, optional): Padding applied to the input tensor. Defaults to 0.
        """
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
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)), mode='constant')
        return jax.nn.avg_pool(x_padded, window_shape=(self.kernel_size, self.kernel_size), strides=(self.stride, self.stride), padding='VALID')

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