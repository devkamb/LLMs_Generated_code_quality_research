import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a 3D convolution, applies minimum operation along a specific dimension, 
    and then applies softmax.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    dim: int

    @nn.compact
    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_channels, D, H, W)
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_channels, H, W)
        """
        # Flax Conv3D expects (batch, D, H, W, C), so we need to permute axes
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='VALID',
            use_bias=True,
        )(x)
        # Output is (N, D', H', W', out_channels)
        # Transpose back to (N, out_channels, D', H', W') for min/softmax logic
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        # Apply minimum along the specified dimension
        x = jnp.min(x, axis=self.dim)
        # x shape: (N, out_channels, H', W') if dim=2 (D')
        # Apply softmax along channel dimension (axis=1)
        x = jax.nn.softmax(x, axis=1)
        return x

batch_size = 128
in_channels = 3
out_channels = 24
D, H, W = 24, 32, 32
kernel_size = 3
dim = 2  # Dimension along which to apply minimum operation (e.g., depth)

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, D, H, W)
    return [jnp.random.rand(batch_size, in_channels, D, H, W).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, dim]