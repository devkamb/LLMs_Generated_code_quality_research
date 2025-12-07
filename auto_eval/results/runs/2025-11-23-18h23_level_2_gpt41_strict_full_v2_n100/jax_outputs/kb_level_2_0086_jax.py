import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a GEMM, GroupNorm, Swish, Multiply, and Swish operations.
    """
    in_features: int
    out_features: int
    num_groups: int
    multiply_weight_shape: tuple

    @nn.compact
    def __call__(self, x):
        # (batch_size, in_features) -> (batch_size, out_features)
        x = nn.Dense(self.out_features)(x)
        # (batch_size, out_features) -> (batch_size, out_features)
        x = nn.GroupNorm(num_groups=self.num_groups, epsilon=1e-5, use_bias=True, use_scale=True)(x)
        # (batch_size, out_features) -> (batch_size, out_features)
        x = x * jax.nn.sigmoid(x)
        # (batch_size, out_features) -> (batch_size, out_features)
        multiply_weight = self.param('multiply_weight', nn.initializers.normal(), self.multiply_weight_shape)
        x = x * multiply_weight
        # (batch_size, out_features) -> (batch_size, out_features)
        x = x * jax.nn.sigmoid(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 256
multiply_weight_shape = (out_features,)

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features, num_groups, multiply_weight_shape]