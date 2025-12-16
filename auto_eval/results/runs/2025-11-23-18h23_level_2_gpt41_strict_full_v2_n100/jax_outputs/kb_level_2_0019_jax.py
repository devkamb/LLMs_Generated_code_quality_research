import jax
import jax.numpy as jnp
from flax import linen as nn

class GroupNorm3D(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        # x: (B, C, D, H, W)
        B, C, D, H, W = x.shape
        assert C == self.num_channels
        assert C % self.num_groups == 0, "num_channels must be divisible by num_groups"
        G = self.num_groups
        x = x.reshape(B, G, C // G, D, H, W)
        mean = jnp.mean(x, axis=(2, 3, 4, 5), keepdims=True)
        var = jnp.var(x, axis=(2, 3, 4, 5), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape(B, C, D, H, W)
        gamma = self.param('gamma', nn.initializers.ones, (1, C, 1, 1, 1))
        beta = self.param('beta', nn.initializers.zeros, (1, C, 1, 1, 1))
        return x * gamma + beta

def hardswish(x):
    return x * jnp.clip(x + 3, 0, 6) / 6

class Model(nn.Module):
    """
    Model that performs:
    1. Conv3D
    2. HardSwish activation
    3. GroupNorm  
    4. Mean pooling across spatial dimensions
    """
    in_channels: int
    out_channels: int
    kernel_size: int
    num_groups: int = 4
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (B, C, D, H, W)
        x = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size, self.kernel_size),
            strides=(1, 1, 1),
            use_bias=self.bias,
            padding='VALID'
        )(x)
        x = hardswish(x)
        x = GroupNorm3D(self.num_groups, self.out_channels)(x)
        x = jnp.mean(x, axis=(2, 3, 4))  # Mean over D, H, W -> (B, C)
        return x

# === Test config ===
batch_size = 1024
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 4

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(
        key,
        (batch_size, in_channels, depth, height, width),
        minval=0.0,
        maxval=1.0
    )
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]