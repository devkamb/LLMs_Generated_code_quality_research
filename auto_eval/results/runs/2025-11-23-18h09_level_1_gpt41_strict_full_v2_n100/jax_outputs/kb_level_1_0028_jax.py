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
        # x: (batch, channels, ...)
        orig_shape = x.shape
        batch_size, num_channels = x.shape[:2]
        rest = x.shape[2:]
        assert num_channels == self.num_channels, "Input channels must match num_channels"

        # Reshape to (batch, num_groups, channels_per_group, ...)
        assert num_channels % self.num_groups == 0, "num_channels must be divisible by num_groups"
        channels_per_group = num_channels // self.num_groups
        new_shape = (batch_size, self.num_groups, channels_per_group) + rest
        x = x.reshape(new_shape)

        # Compute mean and var over (channels_per_group, ...) axes
        axis = tuple(range(2, x.ndim))
        mean = jnp.mean(x, axis=axis, keepdims=True)
        var = jnp.var(x, axis=axis, keepdims=True)

        x_norm = (x - mean) / jnp.sqrt(var + self.eps)
        x_norm = x_norm.reshape(orig_shape)

        if self.use_scale:
            gamma = self.param('gamma', nn.initializers.ones, (self.num_channels,))
            gamma = gamma.reshape((1, self.num_channels) + (1,) * (x_norm.ndim - 2))
            x_norm = x_norm * gamma
        if self.use_bias:
            beta = self.param('beta', nn.initializers.zeros, (self.num_channels,))
            beta = beta.reshape((1, self.num_channels) + (1,) * (x_norm.ndim - 2))
            x_norm = x_norm + beta

        return x_norm

class Model(nn.Module):
    """
    Simple model that performs Group Normalization.
    """
    num_features: int
    num_groups: int

    @nn.compact
    def __call__(self, x):
        gn = GroupNorm(num_groups=self.num_groups, num_channels=self.num_features)
        return gn(x)

batch_size = 112  # scaled up
features = 64
num_groups = 8
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features, num_groups] # num_features