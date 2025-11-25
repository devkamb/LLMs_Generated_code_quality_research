import jax
import jax.numpy as jnp
from flax import linen as nn

class GroupNorm(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        # x: (N, C, H, W)
        N, C, H, W = x.shape
        G = self.num_groups
        assert C % G == 0, "num_channels must be divisible by num_groups"
        x = x.reshape(N, G, C // G, H, W)
        mean = jnp.mean(x, axis=(2, 3, 4), keepdims=True)
        var = jnp.var(x, axis=(2, 3, 4), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape(N, C, H, W)
        gamma = self.param('gamma', nn.initializers.ones, (1, C, 1, 1))
        beta = self.param('beta', nn.initializers.zeros, (1, C, 1, 1))
        return x * gamma + beta

class Model(nn.Module):
    in_channels: int
    out_channels: int
    kernel_size: int
    groups: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        # Convolution
        x_conv = nn.Conv(
            features=self.out_channels,
            kernel_size=(self.kernel_size, self.kernel_size),
            use_bias=True,
            padding='SAME'
        )(x)
        # Group Normalization
        x_norm = GroupNorm(self.groups, self.out_channels, eps=self.eps)(x_conv)
        # Tanh
        x_tanh = jnp.tanh(x_norm)
        # HardSwish: x * relu6(x + 3) / 6
        x_hard_swish = x_tanh * jnp.clip(x_tanh + 3, 0, 6) / 6
        # Residual Addition
        x_res = x_conv + x_hard_swish
        # LogSumExp over channel dimension (axis=1), keepdim=True
        x_logsumexp = jax.scipy.special.logsumexp(x_res, axis=1, keepdims=True)
        return x_logsumexp

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128
kernel_size = 3
groups = 16

def get_inputs():
    # JAX expects float32 by default
    return [jnp.random.rand(batch_size, in_channels, height, width).astype(jnp.float32)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups]