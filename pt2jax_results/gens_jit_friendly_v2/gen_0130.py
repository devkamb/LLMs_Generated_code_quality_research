import jax
import jax.numpy as jnp

class Model:
    def __init__(self, in_features, out_features, bias=True):
        self.gemm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.subtract = jax.random.normal(jax.random.PRNGKey(1), (out_features,))

    def __call__(self, x):
        original_x = x

        # Gemm
        x = jnp.dot(x, self.gemm_weights)

        # Subtract
        x = x - self.subtract

        # GlobalAvgPool
        x = jnp.mean(x, axis=1, keepdims=True)

        # LogSumExp
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)

        # GELU
        x = 0.5 * x * (1 + jax.nn.tanh(jnp.sqrt(2 / jnp.pi) * (x + 0.044715 * jnp.power(x, 3))))

        # ResidualAdd
        x = x + original_x

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]