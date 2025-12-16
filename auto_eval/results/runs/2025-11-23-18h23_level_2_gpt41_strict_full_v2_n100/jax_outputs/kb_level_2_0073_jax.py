import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a matrix multiplication, adds a bias term, and applies ReLU.
    """
    in_features: int
    out_features: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # Linear layer without bias
        x = nn.Dense(self.out_features, use_bias=False)(x)
        # Custom bias parameter
        bias = self.param('bias', jax.nn.initializers.normal(), self.bias_shape)
        x = x + bias
        x = jax.nn.relu(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
bias_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, bias_shape]