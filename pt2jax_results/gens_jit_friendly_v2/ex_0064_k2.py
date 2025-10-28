import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a Gemm, multiplies the result, and applies LeakyReLU.
    """
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        self.gemm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.multiplier = multiplier
        self.negative_slope = negative_slope

    def __call__(self, x):
        x = jnp.dot(x, self.gemm_weights)
        x = x * self.multiplier
        x = jnp.where(x > 0, x, x * self.negative_slope)
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192
multiplier = 2.0
negative_slope = 0.1

def get_inputs():
    return [jax.random.uniform(jax.random.PRNGKey(1), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features, multiplier, negative_slope]