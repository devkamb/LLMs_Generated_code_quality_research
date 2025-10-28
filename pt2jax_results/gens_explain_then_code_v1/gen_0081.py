import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, applies Mish, and applies Mish again.
    """
    in_features: int
    out_features: int

    def setup(self):
        self.linear = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.linear(x)
        x = jax.nn.mish(x)
        x = jax.nn.mish(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]