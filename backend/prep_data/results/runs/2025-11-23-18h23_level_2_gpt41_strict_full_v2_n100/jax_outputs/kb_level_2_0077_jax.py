import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies ReLU, LeakyReLU, GELU, Sigmoid activations, and bias in sequence.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # Flax Conv3D expects (N, D, H, W, C), so we need to transpose
        # PyTorch: (N, C, D, H, W) -> Flax: (N, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            use_bias=False,
            padding='SAME'
        )(x)
        x = nn.relu(x)
        x = nn.leaky_relu(x, negative_slope=0.01)
        x = nn.gelu(x)
        x = nn.sigmoid(x)
        # Add learnable bias
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        # bias shape: (out_channels, 1, 1, 1)
        # x shape: (N, D, H, W, out_channels)
        # Reshape bias to (1, 1, 1, 1, out_channels) for broadcasting
        bias = jnp.reshape(bias, (1, 1, 1, 1, self.out_channels))
        x = x + bias
        # Transpose back to (N, C, D, H, W)
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

batch_size = 64
in_channels = 8
out_channels = 32
depth, height, width = 32, 64, 64
kernel_size = 3
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    # Return a list with a single input array, matching PyTorch's shape: (N, C, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, bias_shape]