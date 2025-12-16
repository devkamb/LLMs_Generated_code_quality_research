import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    A model that performs a matrix multiplication, applies Swish activation, sums with a bias term, and normalizes with GroupNorm.
    """
    in_features: int
    out_features: int
    num_groups: int
    bias_shape: tuple

    @nn.compact
    def __call__(self, x):
        # Linear layer
        x = nn.Dense(self.out_features)(x)
        # Swish activation: x * sigmoid(x)
        x = x * jax.nn.sigmoid(x)
        # Bias addition
        bias = self.param('bias', nn.initializers.normal(), self.bias_shape)
        x = x + bias
        # GroupNorm expects (batch, ..., features)
        # Flax's GroupNorm normalizes over the last axis by default
        x = nn.GroupNorm(num_groups=self.num_groups)(x)
        return x

batch_size = 32768
in_features = 1024
out_features = 4096
num_groups = 64
bias_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]