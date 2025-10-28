import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs:
    1. Conv3D
    2. HardSwish activation
    3. GroupNorm  
    4. Mean pooling across spatial dimensions
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        self.conv = jax.nn.Conv3D(out_channels, kernel_size, padding='SAME', use_bias=bias)
        self.group_norm = jax.nn.GroupNorm(num_groups, out_channels)

    def __call__(self, x):
        x = self.conv(x)                             # (B, C, D, H, W)
        x = x * jax.nn.relu6(x + 3) / 6            # HardSwish activation
        x = self.group_norm(x)                       # Normalization over channels
        x = jnp.mean(x, axis=(2, 3, 4))             # Mean over spatial dims → (B, C)
        return x

# === Test config ===
batch_size = 1024
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 4

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(0), (batch_size, in_channels, depth, height, width))]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]