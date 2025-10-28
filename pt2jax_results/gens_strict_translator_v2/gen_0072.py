import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a matrix multiplication, applies ReLU, and divides by a constant.
    """
    def __init__(self, in_features, out_features, divisor):
        self.linear = jax.nn.Dense(out_features)  # Using JAX's Dense layer
        self.divisor = divisor

    def forward(self, x):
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