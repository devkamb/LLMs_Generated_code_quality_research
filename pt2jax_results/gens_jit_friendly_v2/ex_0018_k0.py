import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        self.conv = jax.nn.Conv3D(out_channels, kernel_size, padding='SAME', strides=(1, 1, 1), feature_group_count=num_groups)
        self.group_norm = jax.nn.GroupNorm(num_groups, out_channels)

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