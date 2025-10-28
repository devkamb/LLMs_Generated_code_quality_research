import jax
import jax.numpy as jnp
from jax import vmap

class Model:
    """
    Simple model that performs 1D Average Pooling.
    """
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: jnp.ndarray) -> jnp.ndarray:
        """
        Applies 1D Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, input_length).

        Returns:
            jnp.ndarray: Output tensor with 1D Average Pooling applied, shape (batch_size, in_channels, output_length).
        """
        # Apply padding
        x_padded = jnp.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode='constant')
        
        # Calculate output length
        output_length = (x.shape[2] + 2 * self.padding - self.kernel_size) // self.stride + 1
        
        # Create an output array
        output = jnp.zeros((x.shape[0], x.shape[1], output_length))

        # Perform average pooling
        for i in range(output_length):
            start = i * self.stride
            end = start + self.kernel_size
            output = output.at[:, :, i].set(jnp.mean(x_padded[:, :, start:end], axis=2))

        return output

batch_size = 64
in_channels = 128
input_length = 65536
kernel_size = 8
stride = 1
padding = 4

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, input_length))
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]