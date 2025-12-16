import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, adds a value, applies Swish, Tanh, GELU, and Hardtanh activation functions.
    """
    in_features: int
    out_features: int
    add_value_shape: tuple

    def setup(self):
        self.matmul = nn.Dense(self.out_features)
        self.add_value = self.param('add_value', jax.nn.initializers.normal(), self.add_value_shape)

    def __call__(self, x):
        x = self.matmul(x)
        x = x + self.add_value
        x = jax.nn.sigmoid(x) * x  # Swish
        x = jnp.tanh(x)
        x = jax.nn.gelu(x)
        x = jnp.clip(x, -1, 1)  # Hardtanh
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
add_value_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, add_value_shape]