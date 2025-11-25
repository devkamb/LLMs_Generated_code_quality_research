import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies Group Normalization, computes the mean
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int

    @nn.compact
    def __call__(self, x):
        # x: (batch_size, in_channels, D, H, W)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = nn.GroupNorm(
            num_groups=self.num_groups,
            epsilon=1e-5,
            use_bias=True,
            use_scale=True
        )(x)
        # Compute mean across all dimensions except batch
        x = jnp.mean(x, axis=(1, 2, 3, 4))
        return x

batch_size = 128
in_channels = 3
out_channels = 24
D, H, W = 24, 32, 32
kernel_size = 3
num_groups = 8

def get_inputs():
    # Returns a list with a single input array of shape (batch_size, in_channels, D, H, W)
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_channels, D, H, W), minval=0.0, maxval=1.0)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups]