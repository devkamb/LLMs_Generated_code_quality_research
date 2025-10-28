import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a Gemm, multiplies the result, and applies LeakyReLU.
    """
    multiplier: float
    negative_slope: float
    out_features: int

    def setup(self):
        self.gemm = nn.Dense(self.out_features)

    def __call__(self, x):
        x = self.gemm(x)
        x = x * self.multiplier
        x = nn.leaky_relu(x, negative_slope=self.negative_slope)
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192
multiplier = 2.0
negative_slope = 0.1

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, multiplier, negative_slope]