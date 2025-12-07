import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication (Gemm), followed by LogSumExp, LeakyReLU, 
    LeakyReLU, GELU, and GELU activations.
    """
    in_features: int
    out_features: int
    bias: bool = True

    @nn.compact
    def __call__(self, x):
        # Gemm
        x = nn.Dense(self.out_features, use_bias=self.bias)(x)
        # LogSumExp
        x = jax.nn.logsumexp(x, axis=1, keepdims=True)
        # LeakyReLU
        x = jax.nn.leaky_relu(x, negative_slope=0.01)
        # LeakyReLU
        x = jax.nn.leaky_relu(x, negative_slope=0.01)
        # GELU
        x = jax.nn.gelu(x)
        # GELU
        x = jax.nn.gelu(x)
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features).astype(jnp.float32)]

def get_init_inputs():
    return [in_features, out_features]