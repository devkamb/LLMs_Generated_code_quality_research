import jax
import jax.numpy as jnp
from flax import linen as nn
from typing import Any, Callable, Sequence

class GroupNorm(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5
    affine: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (N, C, D, H, W)
        N, C, D, H, W = x.shape
        G = self.num_groups
        assert C % G == 0, "num_channels must be divisible by num_groups"
        x = x.reshape((N, G, C // G, D, H, W))
        mean = jnp.mean(x, axis=(2, 3, 4, 5), keepdims=True)
        var = jnp.var(x, axis=(2, 3, 4, 5), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape((N, C, D, H, W))
        if self.affine:
            gamma = self.param('gamma', nn.initializers.ones, (1, C, 1, 1, 1))
            beta = self.param('beta', nn.initializers.zeros, (1, C, 1, 1, 1))
            x = x * gamma + beta
        return x

class Model(nn.Module):
    """
    Model that performs a 3D convolution, applies Group Normalization, minimum, clamp, and dropout.
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    groups: int
    min_value: float
    max_value: float
    dropout_p: float

    @nn.compact
    def __call__(self, x, *, deterministic: bool = False):
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            padding='SAME',
            use_bias=True
        )(x)
        x = GroupNorm(self.groups, self.out_channels)(x)
        x = jnp.minimum(x, self.min_value)
        x = jnp.clip(x, a_min=self.min_value, a_max=self.max_value)
        x = nn.Dropout(rate=self.dropout_p)(x, deterministic=deterministic)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 64, 64
kernel_size = 3
groups = 8
min_value = 0.0
max_value = 1.0
dropout_p = 0.2

def get_inputs():
    # Flax expects (N, C, D, H, W) by default for Conv3D
    return [jnp.random.rand(batch_size, in_channels, depth, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p]