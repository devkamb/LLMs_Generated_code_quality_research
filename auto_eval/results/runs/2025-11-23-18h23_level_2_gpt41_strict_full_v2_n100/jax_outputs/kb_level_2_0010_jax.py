import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a transposed convolution, applies GELU, and normalizes with GroupNorm.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    stride: int
    groups: int
    num_groups: int

    @nn.compact
    def __call__(self, x):
        # Flax ConvTranspose uses (batch, height, width, channels), so we need to transpose
        # Input: (N, C, H, W) -> (N, H, W, C)
        x = jnp.transpose(x, (0, 2, 3, 1))
        x = nn.ConvTranspose(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            strides=(self.stride, self.stride),
            use_bias=True,
            feature_group_count=1,  # PyTorch's groups param is not directly supported for ConvTranspose2d in Flax
            padding='SAME'
        )(x)
        x = nn.gelu(x)
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=1e-5)(x)
        # Output: (N, H, W, C) -> (N, C, H, W)
        x = jnp.transpose(x, (0, 3, 1, 2))
        return x

batch_size   = 128  
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride       = 1
groups = 8
num_groups = 8

def get_inputs():
    # Return a list with a single input array, shape (batch, channels, height, width)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, height, width), dtype=jnp.float32)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, groups, num_groups]