import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, applies GELU, and then applies Softmax.
    """
    in_features: int
    out_features: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        x = nn.gelu(x)
        x = nn.softmax(x, axis=1)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]