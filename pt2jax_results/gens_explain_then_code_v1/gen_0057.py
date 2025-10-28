import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int = 4
    bias: bool = True

    def setup(self):
        self.conv = nn.Conv3D(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size), use_bias=self.bias)
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.out_channels)

    def __call__(self, x):
        x = self.conv(x)                             # (B, C, D, H, W)
        x = jax.nn.hardswish(x)                     # Nonlinear activation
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
    return [jnp.random.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]