import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, applies minimum, and subtracts a constant.
    """
    in_features: int
    out_features: int
    constant: float

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        const = self.constant
        x = jnp.minimum(x, const)
        x = x - const
        return x

batch_size = 128
in_features = 16384
out_features = 16384
constant = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, constant]