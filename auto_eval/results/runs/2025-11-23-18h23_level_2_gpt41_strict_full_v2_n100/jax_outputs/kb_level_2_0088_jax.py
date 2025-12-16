import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, divides by a constant, applies max pooling,
    global average pooling, adds a bias term, and sums along a specific dimension.
    """
    in_channels: int
    out_channels: int
    kernel_size: tuple
    divisor: float
    pool_size: tuple
    bias_shape: tuple
    sum_dim: int

    @nn.compact
    def __call__(self, x):
        # Conv3D: Flax expects (N, D, H, W, C), so we need to transpose
        # Input: (N, C, D, H, W) -> (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=self.kernel_size,
            strides=(1, 1, 1),
            padding='VALID',
            use_bias=False,
        )(x)
        x = x / self.divisor
        # MaxPool3D
        x = nn.max_pool(
            x,
            window_shape=self.pool_size,
            strides=self.pool_size,
            padding='VALID'
        )
        # Global average pooling to (N, 1, 1, 1, C)
        x = jnp.mean(x, axis=(1, 2, 3), keepdims=True)
        # Add bias: bias shape is (out_channels, 1, 1, 1)
        # Flax param: (C, 1, 1, 1) -> (1, 1, 1, 1, C) for broadcasting
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        bias = jnp.reshape(bias, (1, 1, 1, 1, self.out_channels))
        x = x + bias
        # Sum along sum_dim (original PyTorch: sum_dim=1 means channel dim)
        # After transpose, dims: (N, 1, 1, 1, C), so sum_dim=1 is correct if user wants to sum over D
        x = jnp.sum(x, axis=self.sum_dim)
        # Transpose back if needed (not needed here, as output is (N, 1, 1, C))
        return x

batch_size   = 128  
in_channels  = 8            
out_channels = 16  
depth = 16
height = width = 64 
kernel_size = (3, 3, 3)
divisor = 2.0
pool_size = (2, 2, 2)
bias_shape = (out_channels, 1, 1, 1)
sum_dim = 1

def get_inputs():
    # Return a list with a single input array, shape (batch_size, in_channels, depth, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim]