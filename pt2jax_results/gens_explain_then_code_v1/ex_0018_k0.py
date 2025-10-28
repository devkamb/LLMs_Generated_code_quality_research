import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int

    def setup(self):
        self.conv = nn.Conv3D(features=self.out_channels, kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size), padding='SAME')
        self.group_norm = nn.GroupNorm(num_groups=self.num_groups, num_channels=self.out_channels)

    def __call__(self, x):
        x = self.conv(x)
        x = self.group_norm(x)
        x = jnp.mean(x, axis=(1, 2, 3, 4))  # Compute mean across all dimensions except batch
        return x

batch_size = 128
in_channels = 3
out_channels = 24
D, H, W = 24, 32, 32
kernel_size = 3
num_groups = 8

def get_inputs():
    return [jnp.random.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups]