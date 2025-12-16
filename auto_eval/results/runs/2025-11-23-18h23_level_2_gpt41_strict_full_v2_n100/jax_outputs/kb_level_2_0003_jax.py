import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a Gemm, multiplies the result, and applies LeakyReLU.
    """
    in_features: int
    out_features: int
    multiplier: float
    negative_slope: float

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        x = x * self.multiplier
        x = jnp.where(x >= 0, x, self.negative_slope * x)
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192
multiplier = 2.0
negative_slope = 0.1

def get_inputs():
    key = jax.random.PRNGKey(0)
    x = jax.random.uniform(key, (batch_size, in_features))
    return [x]

def get_init_inputs():
    return [in_features, out_features, multiplier, negative_slope]