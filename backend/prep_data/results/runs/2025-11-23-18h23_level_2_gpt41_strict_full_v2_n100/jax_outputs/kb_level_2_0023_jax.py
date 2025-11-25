import jax
import jax.numpy as jnp
from flax import linen as nn

class GroupNorm(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5
    use_bias: bool = True
    use_scale: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (batch, features)
        # Reshape to (batch, num_groups, group_size)
        assert x.shape[-1] == self.num_channels
        group_size = self.num_channels // self.num_groups
        assert self.num_channels % self.num_groups == 0
        orig_shape = x.shape
        x = x.reshape(x.shape[0], self.num_groups, group_size)
        mean = jnp.mean(x, axis=(2,), keepdims=True)
        var = jnp.var(x, axis=(2,), keepdims=True)
        x = (x - mean) / jnp.sqrt(var + self.eps)
        x = x.reshape(orig_shape)
        if self.use_scale:
            gamma = self.param('gamma', nn.initializers.ones, (self.num_channels,))
            x = x * gamma
        if self.use_bias:
            beta = self.param('beta', nn.initializers.zeros, (self.num_channels,))
            x = x + beta
        return x

class Model(nn.Module):
    in_features: int
    out_features: int
    num_groups: int
    hardtanh_min: float
    hardtanh_max: float

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        x = GroupNorm(self.num_groups, self.out_features)(x)
        x = jnp.clip(x, self.hardtanh_min, self.hardtanh_max)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 16
hardtanh_min = -2.0
hardtanh_max = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]