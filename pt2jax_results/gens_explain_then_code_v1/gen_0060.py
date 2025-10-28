import jax
import jax.numpy as jnp
from jax import random

class Model:
    """
    Simple model that performs Max Pooling 2D.
    """
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies Max Pooling 2D to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, height, width).

        Returns:
            jnp.ndarray: Output tensor after Max Pooling 2D, shape (batch_size, channels, pooled_height, pooled_width).
        """
        return jax.nn.max_pool(x, window_shape=(self.kernel_size, self.kernel_size),
                                strides=(self.stride, self.stride),
                                padding=((self.padding, self.padding), (self.padding, self.padding)),
                                dilation=(self.dilation, self.dilation))

batch_size = 32
channels = 64
height = 512
width = 512
kernel_size = 4
stride = 1
padding = 1
dilation = 1

def get_inputs():
    x = random.uniform(random.PRNGKey(0), (batch_size, channels, height, width))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding, dilation]