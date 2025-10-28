import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, applies ReLU, and divides by a constant.
    """
    in_features: int
    out_features: int
    divisor: float

    def setup(self):
        self.linear = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.linear(x)
        x = jax.nn.relu(x)
        x = x / self.divisor
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
divisor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, divisor]