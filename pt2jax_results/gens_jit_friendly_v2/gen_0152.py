import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features.
    """
    def __init__(self, input_size, hidden_size, output_size):
        self.linear1_weights = jax.random.normal(jax.random.PRNGKey(0), (input_size, hidden_size))
        self.linear2_weights = jax.random.normal(jax.random.PRNGKey(1), (hidden_size, output_size))

    def __call__(self, x):
        x = jnp.dot(x, self.linear1_weights)
        x = jax.nn.sigmoid(x)
        x = jnp.dot(x, self.linear2_weights)
        x = jax.scipy.special.logsumexp(x, axis=1)  # compute LogSumExp over features per sample
        return x

batch_size = 16384
input_size = 2048
hidden_size = 4096
output_size = 1024

def get_inputs():
    return [jnp.random.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]