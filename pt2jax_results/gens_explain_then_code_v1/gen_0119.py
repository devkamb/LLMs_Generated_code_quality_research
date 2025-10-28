import jax
import jax.numpy as jnp
from jax import random

class Model:
    """
    Simple model that performs a Gemm, multiplies the result, and applies LeakyReLU.
    """
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        self.gemm = jax.nn.Dense(out_features)
        self.multiplier = multiplier
        self.leaky_relu = lambda x: jax.nn.leaky_relu(x, negative_slope=negative_slope)

    def __call__(self, x):
        x = self.gemm(x)
        x = x * self.multiplier
        x = self.leaky_relu(x)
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