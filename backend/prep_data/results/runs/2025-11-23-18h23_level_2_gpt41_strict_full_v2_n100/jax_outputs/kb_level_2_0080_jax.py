import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a convolution, applies tanh, scaling, adds a bias term, and then max-pools.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    scaling_factor: float
    bias_shape: tuple
    pool_kernel_size: int

    @nn.compact
    def __call__(self, x):
        # Convolution
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(1, 1),
            padding='SAME',
            use_bias=False
        )(x)
        # Tanh activation
        x = jnp.tanh(x)
        # Scaling
        x = x * self.scaling_factor
        # Bias addition (broadcasted)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        # Max-pooling
        x = nn.max_pool(
            x,
            window_shape=(self.pool_kernel_size, self.pool_kernel_size),
            strides=(self.pool_kernel_size, self.pool_kernel_size),
            padding='VALID'
        )
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 256, 256
kernel_size = 3
scaling_factor = 2.0
bias_shape = (out_channels, 1, 1)
pool_kernel_size = 4

def get_inputs():
    # Flax expects NHWC by default, but Conv2d in PyTorch uses NCHW.
    # We'll use NCHW for compatibility, and set Conv to use NCHW.
    # However, Flax's nn.Conv expects NHWC, so we need to transpose.
    # To keep the logic close to PyTorch, we generate NCHW and transpose in the model.
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, height, width))
    # Transpose to NHWC for Flax Conv
    x = jnp.transpose(x, (0, 2, 3, 1))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size]