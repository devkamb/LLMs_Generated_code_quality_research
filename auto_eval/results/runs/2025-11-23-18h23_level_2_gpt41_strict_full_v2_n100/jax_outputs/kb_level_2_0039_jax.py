import jax
import jax.numpy as jnp
from flax import linen as nn

class Model(nn.Module):
    """
    Model that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    """
    input_size: int
    hidden_size: int
    output_size: int

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(self.hidden_size)(x)
        x = jax.nn.sigmoid(x)
        x = nn.Dense(self.output_size)(x)
        x = jax.scipy.special.logsumexp(x, axis=1)  # compute LogSumExp over features per sample
        return x

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [jnp.random.rand(batch_size, input_size).astype(jnp.float32)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]