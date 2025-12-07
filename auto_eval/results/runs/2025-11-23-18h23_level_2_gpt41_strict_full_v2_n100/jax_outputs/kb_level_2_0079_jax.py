import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Simple model that performs a gemm, swish, divide, clamp, tanh, and clamp operations.
    """
    in_features: int
    out_features: int
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.out_features, use_bias=self.bias)(x)
        x = x * jax.nn.sigmoid(x)  # Swish activation
        x = x / 2.0
        x = jnp.clip(x, a_min=-1.0, a_max=1.0)  # Clamp between -1 and 1
        x = jnp.tanh(x)  # Tanh activation
        x = jnp.clip(x, a_min=-1.0, a_max=1.0)  # Clamp between -1 and 1
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]