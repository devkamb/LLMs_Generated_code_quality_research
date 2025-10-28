import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a matrix multiplication, applies Swish activation, and scales the result.
    """
    def __init__(self, in_features, out_features, scaling_factor):
        self.matmul = jax.nn.Dense(out_features)  # Changed to jax.nn.Dense
        self.scaling_factor = scaling_factor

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
    return [jnp.random.rand(batch_size, in_features)]  # Changed to jnp.random.rand

def get_init_inputs():
    return [in_features, out_features, scaling_factor]