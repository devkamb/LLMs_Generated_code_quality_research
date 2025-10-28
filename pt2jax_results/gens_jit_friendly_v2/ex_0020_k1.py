import jax
import jax.numpy as jnp

class Model:
    """
    Model that performs a sequence of operations:
        - Matrix multiplication
        - Summation
        - Max
        - Average pooling
        - LogSumExp
        - LogSumExp
    """
    def __init__(self, in_features, out_features):
        self.linear_weights = jax.random.normal(jax.random.PRNGKey(0), (in_features, out_features))

    def forward(self, x):
        """
        Args:
            x (jnp.ndarray): Input tensor of shape (batch_size, in_features).
        Returns:
            jnp.ndarray: Output tensor of shape (batch_size, 1).
        """
        x = jnp.dot(x, self.linear_weights)  # (batch_size, out_features)
        x = jnp.sum(x, axis=1, keepdims=True)  # (batch_size, 1)
        x = jnp.max(x, axis=1, keepdims=True)  # (batch_size, 1)
        x = jnp.mean(x, axis=1, keepdims=True)  # (batch_size, 1)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)  # (batch_size, 1)
        x = jax.scipy.special.logsumexp(x, axis=1, keepdims=True)  # (batch_size, 1)
        return x

batch_size = 1024
in_features  = 8192  
out_features = 8192

def get_inputs():
    return [jnp.random.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]