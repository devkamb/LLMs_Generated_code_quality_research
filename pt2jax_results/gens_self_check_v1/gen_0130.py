import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a series of operations: Gemm, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd.
    """
    def __init__(self, in_features, out_features, bias=True):
        self.gemm = jax.nn.Dense(out_features, use_bias=bias)
        self.subtract = jax.random.normal(jax.random.PRNGKey(0), (out_features,))

    def __call__(self, x):
        original_x = x

        # Gemm
        x = self.gemm(x)

        # Subtract
        x = x - self.subtract

        # GlobalAvgPool
        x = jnp.mean(x, axis=1, keepdims=True)

        # LogSumExp
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)

        # GELU
        x = jax.nn.gelu(x)

        # ResidualAdd
        x = x + original_x

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [jax.random.normal(jax.random.PRNGKey(0), (batch_size, in_features))]

def get_init_inputs():
    return [in_features, out_features]