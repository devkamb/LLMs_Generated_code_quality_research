import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Tuple, Any

class Model(nn.Module):
    """
    Model that performs a 3D transposed convolution, scaling, average pooling, bias addition, and scaling.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    scale1: float
    scale2: float
    bias_shape: Tuple[int, int, int, int]

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute axes
        # Input x: (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            use_bias=False,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC')
        )(x)
        scale1 = self.param('scale1', lambda rng, shape: jnp.array(self.scale1), ())
        x = x * scale1
        # Average pooling
        x = nn.avg_pool(
            x,
            window_shape=(2, 2, 2),
            strides=(2, 2, 2),
            padding='VALID'
        )
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        # bias shape: (out_channels, 1, 1, 1), need to broadcast to (N, D, H, W, C)
        # Flax output shape: (N, D, H, W, C)
        # So reshape bias to (1, 1, 1, 1, out_channels) and add
        bias = jnp.reshape(bias, (1, 1, 1, 1, self.out_channels))
        x = x + bias
        scale2 = self.param('scale2', lambda rng, shape: jnp.array(self.scale2), ())
        x = x * scale2
        # Back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale1 = 0.5
scale2 = 1.0
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    # Return a list with a single input array of shape (batch_size, in_channels, depth, height, width)
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape]