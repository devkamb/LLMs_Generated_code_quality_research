import jax
import jax.numpy as jnp

class Model:
    """
    Simple model that performs a matrix multiplication, applies ReLU, and divides by a constant.
    """
    def __init__(self, in_features, out_features, divisor):
        self.linear_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.divisor = divisor

    def __call__(self, x):
        x = jnp.dot(x, self.linear_weights)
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