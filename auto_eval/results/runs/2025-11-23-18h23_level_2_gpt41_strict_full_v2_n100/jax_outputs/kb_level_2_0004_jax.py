import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a series of operations:
    1. Transposed 3D convolution
    2. Mean pooling (across depth)
    3. Addition
    4. Softmax (across channels)
    5. Tanh activation
    6. Scaling
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    padding: int
    scaling_factor: float

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose3D expects (N, D, H, W, C), so we need to permute
        # Input x is (B, C, D, H, W) -> (B, D, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 4, 1))
        conv_transpose = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride, self.stride),
            padding=[(self.padding, self.padding)]*3,
            feature_group_count=1,
            use_bias=False,
            dimension_numbers=('NDHWC', 'DHWIO', 'NDHWC'),
        )
        x = conv_transpose(x)  # (B, D, H, W, C_out)
        # Mean pool over depth (axis=1)
        x = jnp.mean(x, axis=1, keepdims=True)  # (B, 1, H, W, C_out)
        # Bias: shape (1, 1, 1, 1, C_out), broadcastable
        bias = self.param('bias', nn.initializers.normal(), (1, 1, 1, 1, self.out_channels))
        x = x + bias
        # Softmax over channels (last axis)
        x = jax.nn.softmax(x, axis=-1)
        # Tanh activation
        x = jnp.tanh(x)
        # Scaling
        x = x * self.scaling_factor
        # Return to (B, C, D, H, W) for compatibility if needed
        x = jnp.transpose(x, (0, 4, 1, 2, 3))
        return x

# === Test config ===
batch_size = 16
in_channels  = 16  
out_channels = 64  
depth = 32
height = width = 128  
kernel_size  = 3
stride       = 1  
padding = 1
scaling_factor = 2.0

def get_inputs():
    # Return a list with a single input array, shape (B, C, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, depth, height, width))
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scaling_factor]