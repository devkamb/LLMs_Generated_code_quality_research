import jax
import jax.numpy as jnp
from flax import linen as nn

class Hardtanh(nn.Module):
    min_val: float = -1.0
    max_val: float = 1.0

    @nn.compact
    def __call__(self, x):
        return jnp.clip(x, self.min_val, self.max_val)

class Mish(nn.Module):
    @nn.compact
    def __call__(self, x):
        return x * jnp.tanh(jax.nn.softplus(x))

class GroupNorm(nn.Module):
    num_groups: int
    num_channels: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        # x: (batch, features)
        # Reshape to (batch, num_groups, group_size)
        assert x.shape[-1] == self.num_channels
        group_size = self.num_channels // self.num_groups
        x_reshaped = x.reshape(x.shape[0], self.num_groups, group_size)
        mean = jnp.mean(x_reshaped, axis=(2,), keepdims=True)
        var = jnp.var(x_reshaped, axis=(2,), keepdims=True)
        x_norm = (x_reshaped - mean) / jnp.sqrt(var + self.eps)
        x_norm = x_norm.reshape(x.shape)
        gamma = self.param('gamma', nn.initializers.ones, (self.num_channels,))
        beta = self.param('beta', nn.initializers.zeros, (self.num_channels,))
        return x_norm * gamma + beta

class Model(nn.Module):
    in_features: int
    out_features: int
    bias_shape: tuple
    num_groups: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features, use_bias=False)(x)
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        x = Hardtanh()(x)
        x = Mish()(x)
        x = GroupNorm(num_groups=self.num_groups, num_channels=self.out_features)(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
bias_shape = (out_features,)
num_groups = 256

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, bias_shape, num_groups]