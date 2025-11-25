import jax
import jax.numpy as jnp
from flax import linen as nn

class InstanceNorm2d(nn.Module):
    num_features: int
    eps: float = 1e-5
    affine: bool = True

    @nn.compact
    def __call__(self, x):
        # x: (batch, channels, height, width)
        mean = jnp.mean(x, axis=(2, 3), keepdims=True)
        var = jnp.var(x, axis=(2, 3), keepdims=True)
        x_norm = (x - mean) / jnp.sqrt(var + self.eps)
        if self.affine:
            gamma = self.param('gamma', nn.initializers.ones, (self.num_features, 1, 1))
            beta = self.param('beta', nn.initializers.zeros, (self.num_features, 1, 1))
            # Reshape gamma and beta to (1, C, 1, 1) for broadcasting
            gamma = gamma[None, ...]
            beta = beta[None, ...]
            x_norm = x_norm * gamma + beta
        return x_norm

class Model(nn.Module):
    """
    Simple model that performs Instance Normalization.
    """
    num_features: int

    @nn.compact
    def __call__(self, x):
        inorm = InstanceNorm2d(num_features=self.num_features)
        return inorm(x)

batch_size = 112  # heavier workload
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = jax.random.uniform(jax.random.PRNGKey(0), (batch_size, features, dim1, dim2))
    return [x]

def get_init_inputs():
    return [features]