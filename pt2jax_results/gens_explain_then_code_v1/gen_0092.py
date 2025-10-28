import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, applies Swish activation, and scales the result.
    """
    in_features: int
    out_features: int
    scaling_factor: float

    def setup(self):
        self.matmul = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.matmul(x)
        x = x * jax.nn.sigmoid(x)  # Swish activation
        x = x * self.scaling_factor
        return x

batch_size = 128
in_features = 32768
out_features = 32768
scaling_factor = 2.0

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]