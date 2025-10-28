import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a 3D convolution, applies minimum operation along a specific dimension, 
    and then applies softmax.
    """
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.dim = dim

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, D, H, W)
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, H, W)
        """
        x = jax.nn.Conv3D(self.out_channels, self.kernel_size)(x)  # Perform 3D convolution
        x = jnp.min(x, axis=self.dim)  # Apply minimum along the specified dimension
        x = jax.nn.softmax(x, axis=1)  # Apply softmax along the channel dimension
        return x

batch_size = 128
in_channels = 3
out_channels = 24  # Increased output channels
D, H, W = 24, 32, 32  # Increased depth
kernel_size = 3
dim = 2  # Dimension along which to apply minimum operation (e.g., depth)

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, dim]