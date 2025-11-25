import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs 3D Average Pooling.
    """
    kernel_size: int
    stride: int = None
    padding: int = 0

    @nn.compact
    def __call__(self, x):
        """
        Applies Average Pooling to the input tensor.

        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, channels, depth, height, width).

        Returns:
            jnp.ndarray: Output tensor with Average Pooling applied, shape depends on kernel_size, stride and padding.
        """
        # Flax expects (N, D, H, W, C) for pooling, but PyTorch uses (N, C, D, H, W)
        # So we need to transpose before and after pooling
        # We'll use nn.avg_pool, which supports 3D pooling
        # kernel_size, stride, and padding must be tuples
        k = (self.kernel_size,) * 3
        s = (self.stride if self.stride is not None else self.kernel_size,) * 3
        p = (self.padding,) * 3

        # Transpose from (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.avg_pool(
            x,
            window_shape=k,
            strides=s,
            padding=[(p[0], p[0]), (p[1], p[1]), (p[2], p[2])]
        )
        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 16
channels = 32
depth = 128
height = 128
width = 256
kernel_size = 3
stride = 2
padding = 1

def get_inputs():
    x = jax.random.uniform(
        jax.random.PRNGKey(0),
        (batch_size, channels, depth, height, width)
    )
    return [x]

def get_init_inputs():
    return [kernel_size, stride, padding]