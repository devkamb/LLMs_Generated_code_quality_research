import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication, subtraction, multiplication, and ReLU activation.
    """
    in_features: int
    out_features: int
    subtract_value: float
    multiply_value: float

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features)(x)
        x = x - self.subtract_value
        x = x * self.multiply_value
        x = jax.nn.relu(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
subtract_value = 2.0
multiply_value = 1.5

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, subtract_value, multiply_value]