import jax
import jax.numpy as jnp
from flax import linen as nn

class InstanceNorm2d(nn.Module):
    num_features: int
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x):
        # x: (batch, 1, 1, num_features)
        mean = jnp.mean(x, axis=(1, 2), keepdims=True)
        var = jnp.var(x, axis=(1, 2), keepdims=True)
        x_norm = (x - mean) / jnp.sqrt(var + self.eps)
        gamma = self.param('gamma', nn.initializers.ones, (1, 1, 1, self.num_features))
        beta = self.param('beta', nn.initializers.zeros, (1, 1, 1, self.num_features))
        return x_norm * gamma + beta

class Model(nn.Module):
    in_features: int
    out_features: int
    eps: float = 1e-5

    def setup(self):
        self.bmm = nn.Dense(self.out_features)
        self.instance_norm = InstanceNorm2d(self.out_features, eps=self.eps)

    def __call__(self, x, y):
        # x: (batch_size, in_features)
        # y: (batch_size, out_features)
        x = self.bmm(x)  # (batch_size, out_features)
        x = x[:, None, None, :]  # (batch_size, 1, 1, out_features)
        x = self.instance_norm(x)  # (batch_size, 1, 1, out_features)
        x = x.squeeze(axis=(1, 2))  # (batch_size, out_features)
        x = x + y
        x = x * y
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    key1, key2 = jax.random.split(jax.random.PRNGKey(0))
    x = jax.random.uniform(key1, (batch_size, in_features))
    y = jax.random.uniform(key2, (batch_size, out_features))
    return [x, y]

def get_init_inputs():
    return [in_features, out_features]