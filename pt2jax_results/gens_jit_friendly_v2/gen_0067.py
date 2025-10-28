import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a GEMM, BatchNorm, GELU, and ReLU in sequence.
    """
    def __init__(self, in_features, out_features):
        self.gemm_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))
        self.batch_norm_mean = jnp.zeros(out_features)
        self.batch_norm_var = jnp.ones(out_features)

    def __call__(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, out_features).
        """
        x = jnp.dot(x, self.gemm_weights)
        x = (x - self.batch_norm_mean) / jnp.sqrt(self.batch_norm_var + 1e-5)
        x = jax.nn.gelu(x)
        x = jax.nn.relu(x)
        return x

batch_size = 16384
in_features = 4096
out_features = 4096

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]